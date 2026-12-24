#!/usr/bin/env python3
"""
Real-time Italian speech -> English text + spoken English (Piper TTS), Jetson version.

mic -> silero-vad (audio callback) -> segment_queue -> worker thread
    (Parakeet via a WARM parakeet-server + NLLB-200 MT) -> tts_queue -> TTS thread
    (Piper synthesis -> aplay)

Differences from live_translate_Thread_jetson_tts.py:
  * Parakeet runs inside `parakeet-server`, started once. The model stays loaded on the GPU,
    so each segment no longer pays for process start + model load + CUDA init.
    The server's log output goes to a file, so the console stays clean.
  * MIN_SILENCE_MS lowered: the sentence is cut sooner after you stop talking.
  * [timing] line after each sentence shows where the time goes.
  * IGNORE_PHRASES and MIN_SEGMENT_SECONDS filter out spurious transcripts (e.g. "Yeah.").
  * Every IT/EN pair is written to a transcript file as it is produced; the path is printed on Ctrl+C.

Requires:
    pip install silero-vad sounddevice soundfile numpy requests ctranslate2 transformers sentencepiece piper-tts
"""

import io
import os
import re
import socket
import subprocess
import sys
import time
import queue
import threading
import numpy as np
import requests
import sounddevice as sd
import soundfile as sf
import ctranslate2
import transformers
from silero_vad import load_silero_vad, VADIterator

# --- Audio / VAD config ---
SAMPLE_RATE = 16000
FRAME_MS = 32
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)

MIC_DEVICE_INDEX = 0  # set to an int from sd.query_devices(), or None for the default

MIN_SILENCE_MS = 500   # silence needed to close a sentence. Lower = faster output, but a short
                       # pause inside a sentence may split it in two. Try 250-500.
SPEECH_PAD_MS = 200

# --- Parakeet (served by parakeet-server) ---
PARAKEET_SERVER_BIN = os.path.expanduser("~/parakeet.cpp/build/examples/server/parakeet-server")
PARAKEET_MODEL = os.path.expanduser("~/parakeet.cpp/models/tdt-0.6b-v3-q8_0.gguf")
SOURCE_LANG_PARAKEET = "it"
SERVER_PORT = 8080
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}/v1/audio/transcriptions"
SERVER_LOG = "/tmp/parakeet-server.log"
SEND_LANGUAGE_FIELD = True   # sends language=it with each request. If the server rejects it,
                             # set this to False.

# --- Translation (NLLB) ---
NLLB_MODEL_DIR = os.path.expanduser("~/models/nllb-200-ct2-fp16")   # converted with --quantization float16
NLLB_HF_TOKENIZER = "facebook/nllb-200-distilled-600M"
NLLB_DEVICE = "cuda"           # needs a CUDA build of CTranslate2; falls back to CPU if it isn't available
NLLB_COMPUTE_TYPE = "float16"  # on GPU: "float16" or "int8_float16" (smaller). The CPU fallback uses int8.
SRC_LANG_NLLB = "ita_Latn"
TGT_LANG_NLLB = "eng_Latn"

# --- Filters for spurious transcripts ---
# Whole-utterance match, case and punctuation ignored: "Yeah." and "yeah" both match "yeah".
IGNORE_PHRASES = {"yeah" , "ciao"}
MIN_SEGMENT_SECONDS = 0.5    # shorter segments (clicks, coughs) are not sent to ASR

# --- TTS config ---
ENABLE_TTS = True
PIPER_VOICE_PATH = os.path.expanduser("./piper_voices/en_GB-alba-medium.onnx")
APLAY_DEVICE = "plughw:1,3"  # see `aplay -l`; None = system default output
MUTE_MIC_DURING_TTS = True   # set to False when using headphones
TTS_COOLDOWN_S = 0.4
TTS_MAX_BACKLOG = 2

# --- Output ---
SHOW_TIMING = True
SAVE_TRANSCRIPT = True
TRANSCRIPT_DIR = os.path.expanduser("~/transcripts")

segment_queue = queue.Queue()
tts_queue = queue.Queue()

worker_ready = threading.Event()   # translator loaded and ASR warmed up
tts_ready = threading.Event()      # TTS finished loading (or failed / disabled)
tts_ok = threading.Event()         # set only if the Piper voice loaded successfully
tts_active = threading.Event()     # set while the system is speaking

http = requests.Session()
transcript_file = None


# ---------------------------------------------------------------- ASR server
def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_asr_server():
    """Start parakeet-server (model loaded once) unless one is already listening.
    Returns the Popen object, or None if an existing server is reused."""
    if port_open(SERVER_PORT):
        print(f"parakeet-server already listening on port {SERVER_PORT}, reusing it.")
        return None

    print("Starting parakeet-server (model loads once)...")
    log = open(SERVER_LOG, "w")
    proc = subprocess.Popen(
        [PARAKEET_SERVER_BIN, "--model", PARAKEET_MODEL, "--port", str(SERVER_PORT)],
        stdout=log,
        stderr=log,
        start_new_session=True,   # so Ctrl+C in the terminal doesn't kill it before the last segment is done
    )
    log.close()

    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"parakeet-server exited early. See {SERVER_LOG}")
        if port_open(SERVER_PORT):
            print("parakeet-server is up.")
            return proc
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"parakeet-server did not start within 120s. See {SERVER_LOG}")


def transcribe_segment(segment: np.ndarray, quiet: bool = False) -> str:
    """Send one speech segment (float32, 16 kHz mono) to the warm server, in memory."""
    buf = io.BytesIO()
    sf.write(buf, segment, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    data = {"model": "parakeet", "response_format": "json"}
    if SEND_LANGUAGE_FIELD:
        data["language"] = SOURCE_LANG_PARAKEET
    try:
        r = http.post(
            SERVER_URL,
            files={"file": ("segment.wav", buf.getvalue(), "audio/wav")},
            data=data,
            timeout=60,
        )
        r.raise_for_status()
        return r.json().get("text", "").strip()
    except Exception as e:
        if not quiet:
            print(f"[ASR error] {e}", file=sys.stderr)
        return ""


def warm_up_asr():
    """One throwaway request so the first real sentence isn't slower than the rest."""
    t0 = time.monotonic()
    transcribe_segment(np.zeros(SAMPLE_RATE, dtype=np.float32), quiet=True)
    print(f"ASR warm-up done ({time.monotonic() - t0:.1f}s).")


# --------------------------------------------------------------- Translation
def load_translator():
    device, compute_type = NLLB_DEVICE, NLLB_COMPUTE_TYPE
    if device == "cuda" and ctranslate2.get_cuda_device_count() == 0:
        print("[NLLB] This CTranslate2 build has no CUDA support, falling back to CPU (int8).",
              file=sys.stderr)
        device, compute_type = "cpu", "int8"
    translator = ctranslate2.Translator(NLLB_MODEL_DIR, device=device, compute_type=compute_type)
    print(f"NLLB running on {device} ({compute_type}).")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        NLLB_HF_TOKENIZER, src_lang=SRC_LANG_NLLB
    )
    return translator, tokenizer


def translate(translator, tokenizer, text: str) -> str:
    if not text:
        return ""
    source = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
    target_prefix = [TGT_LANG_NLLB]
    results = translator.translate_batch([source], target_prefix=[target_prefix])
    target = results[0].hypotheses[0][1:]
    return tokenizer.decode(tokenizer.convert_tokens_to_ids(target))


# ------------------------------------------------------------------- Helpers
def is_ignored(text: str) -> bool:
    cleaned = re.sub(r"[^\w\s']", "", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned in IGNORE_PHRASES


def open_transcript():
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    path = os.path.join(TRANSCRIPT_DIR, time.strftime("transcript_%Y%m%d_%H%M%S.txt"))
    f = open(path, "w", encoding="utf-8")
    f.write(f"# Transcript started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"# {SRC_LANG_NLLB} -> {TGT_LANG_NLLB}\n\n")
    f.flush()
    return f, path


def log_entry(it_text: str, en_text: str):
    """Written (and flushed) as each sentence is produced, so nothing is lost if the run is interrupted."""
    if transcript_file is None or transcript_file.closed:
        return
    stamp = time.strftime("%H:%M:%S")
    transcript_file.write(f"[{stamp}] IT: {it_text}\n           EN: {en_text}\n\n")
    transcript_file.flush()


# ------------------------------------------------------------------- Threads
def worker_loop():
    """ASR + MT thread."""
    print("Loading NLLB-200 translator...")
    translator, tokenizer = load_translator()
    warm_up_asr()
    worker_ready.set()
    print("Worker ready.")

    while True:
        item = segment_queue.get()
        if item is None:  # sentinel to stop
            break
        segment, t_cut = item

        if len(segment) < MIN_SEGMENT_SECONDS * SAMPLE_RATE:
            continue

        t0 = time.monotonic()
        it_text = transcribe_segment(segment)
        t_asr = time.monotonic() - t0
        if not it_text:
            continue

        if is_ignored(it_text):
            print(f"[ignored] {it_text}")
            continue

        t1 = time.monotonic()
        en_text = translate(translator, tokenizer, it_text)
        t_mt = time.monotonic() - t1

        print(f"IT: {it_text}")
        print(f"EN: {en_text}")
        if SHOW_TIMING:
            print(f"[timing] ASR {t_asr:.2f}s | MT {t_mt:.2f}s | "
                  f"from VAD cut to text {time.monotonic() - t_cut:.2f}s")
        print()
        log_entry(it_text, en_text)

        if ENABLE_TTS and tts_ok.is_set() and en_text:
            while tts_queue.qsize() >= TTS_MAX_BACKLOG:
                try:
                    tts_queue.get_nowait()
                except queue.Empty:
                    break
            tts_queue.put(en_text)


def tts_loop():
    """TTS thread: Piper synthesis streamed sentence-by-sentence into aplay."""
    try:
        from piper import PiperVoice
        print("Loading Piper voice...")
        voice = PiperVoice.load(PIPER_VOICE_PATH)
        sample_rate = voice.config.sample_rate
        tts_ok.set()
        print(f"Piper ready ({sample_rate} Hz).")
    except Exception as e:
        print(f"[TTS disabled] could not load Piper voice: {e}", file=sys.stderr)
        tts_ready.set()
        return
    tts_ready.set()

    aplay_cmd = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1"]
    if APLAY_DEVICE:
        aplay_cmd += ["-D", APLAY_DEVICE]

    while True:
        text = tts_queue.get()
        if text is None:
            break

        tts_active.set()
        try:
            player = subprocess.Popen(aplay_cmd, stdin=subprocess.PIPE)
            try:
                for chunk in voice.synthesize(text):
                    player.stdin.write(chunk.audio_int16_bytes)
            finally:
                player.stdin.close()
                player.wait()
        except Exception as e:
            print(f"[TTS error] {e}", file=sys.stderr)

        time.sleep(TTS_COOLDOWN_S)
        if tts_queue.empty():
            tts_active.clear()


# ---------------------------------------------------------------------- Main
def main():
    global transcript_file

    print("Loading silero-vad...")
    vad_model = load_silero_vad()
    vad_iterator = VADIterator(
        vad_model,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=MIN_SILENCE_MS,
        speech_pad_ms=SPEECH_PAD_MS,
    )

    server_proc = None
    worker = None
    tts_thread = None
    transcript_path = None

    try:
        server_proc = start_asr_server()

        if SAVE_TRANSCRIPT:
            transcript_file, transcript_path = open_transcript()

        worker = threading.Thread(target=worker_loop, daemon=True)
        worker.start()

        if ENABLE_TTS:
            tts_thread = threading.Thread(target=tts_loop, daemon=True)
            tts_thread.start()
        else:
            tts_ready.set()

        # Finish all heavy loading BEFORE the mic opens (loading during capture caused overflow).
        print("Waiting for models to finish loading before opening the microphone...")
        if not worker_ready.wait(timeout=300):
            print("Warning: worker still not ready after 300s, continuing anyway.", file=sys.stderr)
        if not tts_ready.wait(timeout=300):
            print("Warning: TTS still not ready after 300s, continuing anyway.", file=sys.stderr)

        speech_buffer = []
        in_speech = False
        was_muted = False
        overflow_count = 0

        print(f"Listening (Italian -> {TGT_LANG_NLLB}, spoken output: "
              f"{'on' if tts_ok.is_set() else 'off'})... Ctrl+C to stop and save.")

        def callback(indata, frames, time_info, status):
            nonlocal speech_buffer, in_speech, overflow_count, was_muted
            if status:
                overflow_count += 1
                print(f"[audio status] {status}  (total: {overflow_count})", file=sys.stderr)

            if MUTE_MIC_DURING_TTS and tts_active.is_set():
                if not was_muted:
                    was_muted = True
                    in_speech = False
                    speech_buffer = []
                    vad_iterator.reset_states()
                return
            was_muted = False

            # Everything below must stay fast: no I/O, no network calls.
            audio_chunk = indata[:, 0].copy()
            event = vad_iterator(audio_chunk, return_seconds=False)

            if in_speech:
                speech_buffer.append(audio_chunk)

            if event:
                if "start" in event and not in_speech:
                    in_speech = True
                    speech_buffer = [audio_chunk]
                if "end" in event and in_speech:
                    in_speech = False
                    segment = np.concatenate(speech_buffer)
                    speech_buffer = []
                    segment_queue.put((segment, time.monotonic()))  # hand off, don't process here

        with sd.InputStream(
            device=MIC_DEVICE_INDEX,
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SIZE,
            dtype="float32",
            latency="high",
            callback=callback,
        ):
            try:
                while True:
                    sd.sleep(1000)
            except KeyboardInterrupt:
                print("\nStopping... finishing the sentences already captured.")

        # Sentinels go behind any queued segments, so pending sentences are still processed.
        segment_queue.put(None)
        tts_queue.put(None)
        if worker:
            worker.join(timeout=30)
        if tts_thread:
            tts_thread.join(timeout=10)

    finally:
        if transcript_file is not None and not transcript_file.closed:
            transcript_file.close()
            print(f"Transcript saved to: {transcript_path}")
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
        print("Stopped.")


if __name__ == "__main__":
    main()