#!/usr/bin/env python3
"""
Real-time Italian speech  (threaded version):
mic -> silero-vad (segmentation, in callback) -> queue -> worker thread -> Parakeet  (ASR) -> stdout

Fixes "input overflow": the audio callback NEVER blocks on transcription. 
It only buffers audio and runs VAD, then hands finished speech segments off to a background worker thread via a queue.

Requires:
    pip install silero-vad sounddevice soundfile numpy 
"""

import subprocess
import tempfile
import os
import sys
import queue
import threading
import numpy as np
import sounddevice as sd
import soundfile as sf
from silero_vad import load_silero_vad, VADIterator

# --- Config ---
SAMPLE_RATE = 16000
FRAME_MS = 32
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)

MIC_DEVICE_INDEX = 5   # set to an int from sd.query_devices() if the default is wrong

PARAKEET_BIN = os.path.expanduser("~/parakeet.cpp/build/examples/cli/parakeet-cli")
#PARAKEET_MODEL = os.path.expanduser("~/parakeet.cpp/models/tdt-0.6b-v3-q8_0.gguf")
PARAKEET_MODEL = os.path.expanduser("~/parakeet.cpp/models/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf")
SOURCE_LANG_PARAKEET = "it"

MIN_SILENCE_MS = 500
SPEECH_PAD_MS = 200

segment_queue = queue.Queue()

avoid =["Mm." ,"Okay." , "Yeah." , " Hmm." , "Bene."]

def transcribe_wav(path: str) -> str:
    result = subprocess.run(
        [
            PARAKEET_BIN, "transcribe", 
            "--model", PARAKEET_MODEL,
            "--input", path,
            "--lang", SOURCE_LANG_PARAKEET,
            "--device", "cpu", # forzo esecuzione cpu per il PC ASUS
            #"--device", "cuda",
        ],
        capture_output=True,
        text=True,
    )
    lines = [l.strip() for l in result.stdout.splitlines() if l.strip()]
    if not lines and result.stderr:
        print(f"[parakeet-cli stderr] {result.stderr.strip()}", file=sys.stderr)
    return " ".join(lines)


def worker_loop():
    """Runs on its own thread. Pulls finished speech segments off the queue and does all the slow work (ASR + MT) here, never blocking the audio callback."""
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
            print( it_text)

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
    stop_event = threading.Event()

    speech_buffer = []
    in_speech = False

    print(f"Listening Italian ... Ctrl+C to stop.")
    overflow_count = 0

    def callback(indata, frames, time_info, status): 
        nonlocal speech_buffer, in_speech, overflow_count
        if status:
            overflow_count += 1
            print(f"[audio status] {status}  (total: {overflow_count})", file=sys.stderr)

        # Everything below must stay fast — no I/O, no subprocess calls.
        audio_chunk = indata.flatten()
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
        latency="high",       # gives PortAudio more buffering headroom
        callback=callback,
    ):
        try:
            while True:
                stop_event.wait()  # Blocks at 0% CPU until Ctrl+C (SIGINT)
        except KeyboardInterrupt:
            print("\nStopping...")
            segment_queue.put(None)
            worker.join(timeout=5)
            print("Stopped.")

if __name__ == "__main__":
    main()
