#!/usr/bin/env python3
"""
Real-time Italian speech -> English text + spoken English (Piper TTS):

mic -> silero-vad (in audio callback) -> segment_queue -> worker thread
    (Parakeet TDT v3 ASR + NLLB-200 MT) -> tts_queue -> TTS thread
    (Piper synthesis -> aplay playback)

The audio callback never blocks: it only buffers audio and runs VAD.
ASR/MT run on the worker thread, speech synthesis/playback on the TTS thread.

Requires:
    pip install silero-vad sounddevice soundfile numpy ctranslate2 transformers sentencepiece piper-tts
    sudo apt install alsa-utils      # provides aplay (usually already installed)
"""

import subprocess
import tempfile
import os
import sys
import time
import queue
import threading
import numpy as np
import sounddevice as sd
import soundfile as sf
import ctranslate2
import transformers
from silero_vad import load_silero_vad, VADIterator

# --- Config ---
SAMPLE_RATE = 16000
FRAME_MS = 32
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)

MIC_DEVICE_INDEX = 24  # set to an int from sd.query_devices(), or None for the default

PARAKEET_BIN = os.path.expanduser("~/parakeet.cpp/build/examples/cli/parakeet-cli")
PARAKEET_MODEL = os.path.expanduser("~/parakeet.cpp/models/tdt-0.6b-v3-q8_0.gguf")
SOURCE_LANG_PARAKEET = "it"

NLLB_MODEL_DIR = os.path.expanduser("~/models/nllb-200-ct2-fp16")
NLLB_HF_TOKENIZER = "facebook/nllb-200-distilled-600M"
SRC_LANG_NLLB = "ita_Latn"
TGT_LANG_NLLB = "eng_Latn"

MIN_SILENCE_MS = 500
SPEECH_PAD_MS = 200

# --- TTS config ---
ENABLE_TTS = True
# The voice language must match TGT_LANG_NLLB (English voice for eng_Latn).
PIPER_VOICE_PATH = os.path.expanduser("~/piper_voices/en_GB-alba-medium.onnx")
APLAY_DEVICE = "plughw:0,3"  # e.g. "plughw:0,0" (see `aplay -l`); None = system default output
MUTE_MIC_DURING_TTS = True   # prevents the speaker output from being re-captured by the mic.
                             # Set to False when using headphones, so speech is not lost during playback.
TTS_COOLDOWN_S = 0.4         # keep the mic muted briefly after playback ends (room echo tail)
TTS_MAX_BACKLOG = 2          # if speech outpaces TTS, drop the oldest waiting sentences

segment_queue = queue.Queue()
tts_queue = queue.Queue()

nllb_ready = threading.Event()   # set when the translator is loaded
tts_ready = threading.Event()    # set when TTS finished loading (or failed / disabled)
tts_ok = threading.Event()       # set only if the Piper voice loaded successfully
tts_active = threading.Event()   # set while the system is speaking


avoid =["Mm." ,"Okay." , "Yeah." , "Hmm." , "Bene." , ""]

def transcribe_wav(path: str) -> str:
    result = subprocess.run(
        [
            PARAKEET_BIN, "transcribe",
            "--model", PARAKEET_MODEL,
            "--input", path,
            "--lang", SOURCE_LANG_PARAKEET,
            "--device", "cuda",
        ],
        capture_output=True,
        text=True,
    )
    lines = [l.strip() for l in result.stdout.splitlines() if l.strip()]
  # if not lines and result.stderr:
  #     print(f"[parakeet-cli stderr] {result.stderr.strip()}", file=sys.stderr)
    return " ".join(lines)


def load_translator():
    translator = ctranslate2.Translator(NLLB_MODEL_DIR, device="cuda")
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


def worker_loop():
    """ASR + MT thread. Pulls finished speech segments off the queue,
    prints the transcript/translation, and hands the translation to the TTS thread."""
    print("Loading NLLB-200 translator...")
    translator, tokenizer = load_translator()
    nllb_ready.set()
    print("Worker ready.")

    while True:
        segment = segment_queue.get()
        if segment is None:  # sentinel to stop
            break

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, segment, SAMPLE_RATE, subtype="PCM_16")
            it_text = transcribe_wav(tmp.name)
            os.unlink(tmp.name)

        if (it_text not in avoid):
            en_text = translate(translator, tokenizer, it_text)
            print(f"IT: {it_text}")
            print(f"EN: {en_text}\n")

            if ENABLE_TTS and tts_ok.is_set() and en_text:
                # Keep latency bounded: if TTS is falling behind, drop the oldest waiting lines.
                while tts_queue.qsize() >= TTS_MAX_BACKLOG:
                    try:
                        tts_queue.get_nowait()
                    except queue.Empty:
                        break
                tts_queue.put(en_text)


def tts_loop():
    """TTS thread. Loads the Piper voice, then speaks each translated sentence.
    Synthesis is streamed sentence-by-sentence into `aplay`, so playback starts
    as soon as the first sentence is ready."""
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
        if text is None:  # sentinel to stop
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


def main():
    print("Loading silero-vad...")
    vad_model = load_silero_vad()
    vad_iterator = VADIterator(
        vad_model,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=MIN_SILENCE_MS,
        speech_pad_ms=SPEECH_PAD_MS,
    )

    worker = threading.Thread(target=worker_loop, daemon=True)
    worker.start()

    tts_thread = None
    if ENABLE_TTS:
        tts_thread = threading.Thread(target=tts_loop, daemon=True)
        tts_thread.start()
    else:
        tts_ready.set()

    # Let the heavy model loading finish BEFORE the mic opens, so loading
    # doesn't compete with the real-time audio thread (this caused startup overflow).
    print("Waiting for models to finish loading before opening the microphone...")
    if not nllb_ready.wait(timeout=300):
        print("Warning: translator still not ready after 300s, continuing anyway.", file=sys.stderr)
    if not tts_ready.wait(timeout=300):
        print("Warning: TTS still not ready after 300s, continuing anyway.", file=sys.stderr)

    speech_buffer = []
    in_speech = False
    was_muted = False
    overflow_count = 0

    print(f"Listening (Italian -> {TGT_LANG_NLLB}, spoken output: "
          f"{'on' if tts_ok.is_set() else 'off'})... Ctrl+C to stop.")

    def callback(indata, frames, time_info, status):
        nonlocal speech_buffer, in_speech, overflow_count, was_muted
        if status:
            overflow_count += 1
            #print(f"[audio status] {status}  (total: {overflow_count})", file=sys.stderr)

        # While the system is speaking, ignore the mic so our own voice isn't re-transcribed.
        if MUTE_MIC_DURING_TTS and tts_active.is_set():
            if not was_muted:
                was_muted = True
                in_speech = False
                speech_buffer = []
                vad_iterator.reset_states()
            return
        was_muted = False

        # Everything below must stay fast: no I/O, no subprocess calls.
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
                segment_queue.put(segment)  # hand off, don't process here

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
            print("\nStopping...")
            segment_queue.put(None)
            tts_queue.put(None)
            worker.join(timeout=5)
            if tts_thread:
                tts_thread.join(timeout=5)
            print("Stopped.")


if __name__ == "__main__":
    main()
