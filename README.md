# Line-by-Line Explanation & Teaching Guide: Real-Time Threaded Speech Recognition (`sounddevice` + `silero-vad` + `parakeet-cli`)

This guide breaks down every section and line of your Python script in detail, with dedicated deep dives into `sounddevice`, the audio callback contract, Silero VAD, and the Producer–Consumer concurrency model—structured so you can easily adapt it into lecture notes, slides, or student lab exercises.

---

## 1. Big-Picture Architecture: Why This Program Is Threaded

Real-time audio programming has one golden rule: **the audio callback must never block**.

Audio hardware captures sound continuously at a fixed rate (here, 16,000 samples per second). The OS/PortAudio driver hands your program small chunks of audio every 32 ms. If your callback takes longer than ~32 ms (for instance, running a neural network or spawning a subprocess), the hardware/driver ring buffer fills up before the callback returns, causing an **`input overflow`** (dropped audio).

This script solves that using the **Producer–Consumer pattern**:

```mermaid
flowchart TB
    Mic["Microphone / ADC"] -->|"Audio frames (16 kHz, 32 ms)"| PA["PortAudio C Thread"]
    PA -->|"Invokes callback(indata, frames, time_info, status)"| CB["callback() — Producer"]
    CB -->|"Runs fast Silero VAD"| VAD{"Speech event?"}
    VAD -->|"Accumulates chunks"| Buf["speech_buffer"]
    VAD -->|"'end' event: np.concatenate()"| Q[("queue.Queue()")]
    Q -->|".get() blocks until ready"| W["worker_loop() — Consumer Thread"]
    W -->|"Writes temp .wav"| TMP["tempfile + soundfile"]
    TMP -->|"subprocess.run()"| ASR["parakeet-cli (CUDA ASR)"]
    ASR -->|"stdout"| Out["Terminal Output"]
```

---

## 2. Line-by-Line Code Walkthrough

### 2.1 Shebang & Module Docstring

```python
#!/usr/bin/env python3
"""
Real-time Italian speech  (threaded version):
mic -> silero-vad (segmentation, in callback) -> queue -> worker thread ->
Parakeet TDT v3 Q8_0 (ASR) -> stdout

Fixes "input overflow": the audio callback NEVER blocks on transcription. 
It only buffers audio and runs VAD, then hands finished speech
segments off to a background worker thread via a queue.

Requires:
    pip install silero-vad sounddevice soundfile numpy
"""
```

- `#!/usr/bin/env python3`: Unix shebang line. If the script has execute permissions (`chmod +x script.py`), the shell looks up `python3` in the user's `$PATH` via `/usr/bin/env`.
- Docstring (`"""..."""`): Documents the data pipeline, the architectural fix (decoupling real-time capture from slow ASR inference), and `pip` dependencies. 

---

### 2.2 Imports

```python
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
```

| Import | Role in the Script |
|---|---|
| `subprocess` | Spawns the external C++ binary `parakeet-cli` to perform GPU transcription. |
| `tempfile` | Safely creates temporary `.wav` files in the OS temp directory (e.g., `/tmp`). |
| `os` | Expands `~` in file paths (`os.path.expanduser`) and deletes temp files (`os.unlink`). |
| `sys` | Provides `sys.stderr` for diagnostic/error logging separate from `stdout` transcription output. |
| `queue` | Provides `queue.Queue`, a **thread-safe** FIFO queue (built-in locking). |
| `threading` | Spawns and joins the background consumer thread (`worker_loop`). |
| `numpy as np` | Handles audio buffers as numerical arrays and concatenates speech chunks (`np.concatenate`). |
| `sounddevice as sd` | Python wrapper around **PortAudio** for cross-platform audio I/O. |
| `soundfile as sf` | Wrapper around **libsndfile** to serialize NumPy arrays to `.wav` files (`PCM_16`). |
| `silero_vad` | Pre-trained PyTorch/ONNX Voice Activity Detection (VAD) model and its streaming state wrapper `VADIterator`. |

---

### 2.3 Configuration Constants & Shared State

```python
# --- Config ---
SAMPLE_RATE = 16000
FRAME_MS = 32
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)
```

- `SAMPLE_RATE = 16000`: 16,000 samples per second (16 kHz). Standard for speech recognition models, and one of only two rates (`8000` or `16000`) supported by Silero VAD.
- `FRAME_MS = 32`: Duration of each audio block in milliseconds.
- `FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)`: Evaluates to `16000 * 32 / 1000 = 512` samples.
  - **Why specifically 32 ms / 512 samples?** Silero VAD v5+ at 16 kHz requires chunks of **exactly 512 samples** (32 ms). Choosing `FRAME_MS = 32` ensures `sounddevice` delivers chunks of the exact size Silero expects without extra re-chunking logic.

```python
MIC_DEVICE_INDEX = 5   # set to an int from sd.query_devices() if the default is wrong
```

- PortAudio assigns each audio input/output device an integer index. Setting `MIC_DEVICE_INDEX = 5` forces a specific microphone instead of the OS default (`None`). Students can run `python3 -m sounddevice` in a terminal to see their own machine's device indices.

```python
PARAKEET_BIN = os.path.expanduser("~/parakeet.cpp/build/examples/cli/parakeet-cli")
PARAKEET_MODEL = os.path.expanduser("~/parakeet.cpp/models/tdt-0.6b-v3-q8_0.gguf")
SOURCE_LANG_PARAKEET = "it"
```

- `os.path.expanduser("~")` expands `~` into the user's home directory (e.g., `/home/marco`). Unlike shell commands, Python's `subprocess.run` and `open` do **not** expand `~` automatically.
- Points to the `parakeet.cpp` CLI executable and a quantized (`Q8_0`, 8-bit) GGUF model for Parakeet TDT 0.6B v3, configured for Italian (`"it"`).

```python
MIN_SILENCE_MS = 500
SPEECH_PAD_MS = 200

segment_queue = queue.Queue()

avoid =["Mm." ,"Okay." , "Yeah." , " Hmm." , "Bene."]
```

- `MIN_SILENCE_MS = 500`: Silero VAD waits for 500 ms (0.5 s) of continuous silence before declaring a speech segment finished (`"end"`). Prevents splitting sentences during brief natural pauses.
- `SPEECH_PAD_MS = 200`: Padding duration (200 ms) used by `VADIterator` when computing start/end boundaries. *(See Section 4 for an important nuance about how this interacts with `speech_buffer`!)*
- `segment_queue = queue.Queue()`: Unbounded thread-safe FIFO queue connecting the audio callback (producer) to the worker thread (consumer).
- `avoid`: A filter list of short filler/hallucinated utterances to suppress from terminal output. 

---

### 2.4 Transcription Helper: `transcribe_wav(path: str) -> str`

```python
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
    if not lines and result.stderr:
        print(f"[parakeet-cli stderr] {result.stderr.strip()}", file=sys.stderr)
    return " ".join(lines)
```

- **`subprocess.run([...], capture_output=True, text=True)`**:
  - Passing a list of strings (instead of a single shell string with `shell=True`) avoids shell injection and handles spaces in paths safely.
  - `capture_output=True` captures both `stdout` and `stderr` into `result.stdout` and `result.stderr`.
  - `text=True` decodes raw bytes into Python `str` using the default encoding.
- **Line cleaning**: `[l.strip() for l in result.stdout.splitlines() if l.strip()]` splits output by newlines, strips leading/trailing whitespace, and drops blank lines.
- **Error visibility**: Only logs `stderr` if `stdout` produced no non-empty lines (many C++ inference tools log progress or model info to `stderr` even on success).
- **Return value**: Joins all non-empty output lines into a single space-separated string.



---

### 2.5 Consumer Thread: `worker_loop()`

```python
def worker_loop():
    """Runs on its own thread. Pulls finished speech segments off the queue
    and does all the slow work (ASR + MT) here, never blocking the audio callback."""
    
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
            
```

Key concepts to highlight for students:

1. **Blocking Queue Read (`segment_queue.get()`)**:
   - Unlike polling with `while` + `time.sleep()`, `queue.Queue.get()` puts the thread to sleep at the OS condition-variable level until an item is available—using **0% CPU** while idle.
2. **Sentinel / Poison Pill Pattern (`if segment is None: break`)**:
   - Standard pattern for cleanly shutting down a consumer thread. When `main()` catches `Ctrl+C`, it pushes `None` into the queue so `worker_loop()` finishes any already-queued segments before exiting cleanly.
3. **Temporary WAV File (`tempfile.NamedTemporaryFile` + `soundfile.write`)**:
   - `suffix=".wav"` ensures `parakeet-cli` (or `libsndfile`) recognizes the file format.
   - `delete=False` keeps the file on disk when the `with` block closes or if you inspect it, and `os.unlink(tmp.name)` manually removes it afterward.
   - `subtype="PCM_16"` converts the `float32` array (`-1.0` to `+1.0`) into signed 16-bit integer PCM samples (`-32768` to `+32767`), the universal standard for ASR tools.
   - *(Teaching improvement: Moving `transcribe_wav` outside the `with` block and wrapping `os.unlink(tmp.name)` in a `try ... finally` block prevents leaked temp files if `transcribe_wav` raises an exception, and avoids holding an open file descriptor while the subprocess reads the file.)*
4. **Output Filtering**:
   - `if (it_text not in avoid): print(it_text)` skips filler words. 

---

### 2.6 `main()`: Setup, Callback, Stream Lifecycle, and Shutdown

#### Initialization & Worker Startup

```python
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
```

- `load_silero_vad()` loads the pre-trained Silero VAD model weights.
- `VADIterator(...)` wraps the model in a stateful object so each 512-sample chunk updates internal recurrent neural network (RNN) hidden states and tracks silence timers.
- `daemon=True`: Marks the worker thread as a **daemon thread**, meaning Python will not hang forever on exit if something goes wrong during shutdown. Even with `daemon=True`, `main()` still sends the `None` sentinel and calls `worker.join(timeout=5)` so the current transcription finishes gracefully.

#### Closure Variables & `nonlocal`

```python
    speech_buffer = []
    in_speech = False

    print(f"Listening Italian ... Ctrl+C to stop.")
    overflow_count = 0

    def callback(indata, frames, time_info, status):
        nonlocal speech_buffer, in_speech, overflow_count
```

- `callback` is a **nested function (closure)** defined inside `main()`.
- Why `nonlocal`? In Python, reading an enclosing scope variable works automatically, but **rebinding** (`in_speech = True`, `speech_buffer = []`, `overflow_count += 1`) would otherwise create *local* variables inside `callback` and raise `UnboundLocalError`! `nonlocal` tells Python these names refer to the variables in `main()`'s scope.

---

## 3. Deep Dive: `sounddevice.InputStream` & the Callback Function

This is the section you specifically asked about—including the Italian comment in your code:
`# da capire i due parametri frames e time_info se vengono utilizzati`

### 3.1 `sd.InputStream(...)` Constructor Parameters

```python
    with sd.InputStream(
        device=MIC_DEVICE_INDEX,
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SIZE,
        dtype="float32",
        latency="high",       # gives PortAudio more buffering headroom
        callback=callback,
    ):
```

Every parameter passed to `sd.InputStream`:

| Parameter | Value in Code | Meaning & Behavior |
|---|---|---|
| `device` | `MIC_DEVICE_INDEX` (`5`) | Integer ID (or device name substring) selecting the recording hardware. `None` uses the OS default input device. |
| `channels` | `1` | Mono audio (1 channel). Speech recognition & Silero VAD operate on mono audio. Determines the 2nd dimension of `indata`: `(frames, 1)`. |
| `samplerate` | `16000` | Samples per second (Hz). Must match what Silero VAD and Parakeet expect. |
| `blocksize` | `FRAME_SIZE` (`512`) | Requested number of frames per callback invocation (`512` frames at `16000` Hz = `32 ms`). If `0` or `None`, PortAudio chooses a variable/default block size automatically. |
| `dtype` | `"float32"` | NumPy data type of samples in `indata`. `'float32'` represents audio normalized between `-1.0` and `+1.0`, which PyTorch/Silero VAD expects directly without rescaling. |
| `latency` | `"high"` | Tells PortAudio to allocate larger internal driver/OS ring buffers. Increases total end-to-end delay slightly, which is irrelevant for transcription and **greatly reduces `input overflow`** caused by OS scheduling jitter or Python's GIL. |
| `callback` | `callback` | Registers non-blocking callback mode. PortAudio runs a dedicated high-priority C thread that calls this Python function whenever `blocksize` frames are ready. |

> **Context Manager (`with sd.InputStream(...)`):**
> Entering the `with` block automatically calls `.start()` on the audio stream; exiting it (whether normally or via `KeyboardInterrupt`) automatically calls `.stop()` and `.close()`, releasing the audio device cleanly.

---

### 3.2 All 4 Parameters of `callback(indata, frames, time_info, status)`

When `sounddevice` uses a callback on an `InputStream`, PortAudio/CFFI **always invokes your function positionally with exactly 4 arguments**:

```python
def callback(indata: np.ndarray, frames: int, time_info, status: sd.CallbackFlags) -> None:
```

#### 1. `indata` (`numpy.ndarray`)
- **Shape**: `(frames, channels)` → here `(512, 1)`.
- **Dtype**: `float32` (matches `dtype="float32"`).
- **Important memory lifetime detail**: `indata` wraps PortAudio's temporary C buffer for the duration of *this callback call only*. As soon as `callback` returns, PortAudio may overwrite that memory for the next audio block.
  - That is why line 121 does:
    ```python
    audio_chunk = indata[:, 0].copy()
    ```
  - `indata[:, 0]` slices all rows of channel `0`, turning a 2D array of shape `(512, 1)` into a 1D array of shape `(512,)`.
  - `.copy()` allocates a brand-new NumPy array owned by Python so it stays safe inside `speech_buffer` and `segment_queue` after the callback returns. Without `.copy()`, every element in `speech_buffer` could end up pointing to overwritten buffer memory!

#### 2. `frames` (`int`) — *Not used in body, but required by signature*
- Equals the number of audio frames in `indata` (i.e. `indata.shape[0]`, which is `512` here because `blocksize=512`).
- **Why is it in the signature if unused?**
  - `sounddevice` calls `callback(indata, frames, time, status)` with 4 positional arguments. If you remove `frames`, Python immediately crashes with `TypeError: callback() takes 3 positional arguments but 4 were given`.
- **When *would* a program use `frames`?**
  - When `blocksize=0` (letting PortAudio pick variable-size blocks dynamically), or in C/RawInputStream callbacks where `indata` is a raw byte buffer rather than a NumPy array with `.shape`.

#### 3. `time_info` (CFFI `CData` struct `PaStreamCallbackTimeInfo*`) — *Not used in body, but required by signature*
- A C struct exposed via CFFI containing high-precision timestamps (in seconds, relative to the PortAudio stream clock):
  - `time_info.inputBufferAdcTime`: Time when the **first sample** of `indata` was captured at the microphone's Analog-to-Digital Converter (ADC). *(Note: Some OS audio backends/drivers report `0.0` if hardware timestamps aren't supported.)*
  - `time_info.currentTime`: Current stream time when the callback was invoked.
  - `time_info.outputBufferDacTime`: Output DAC timestamp (relevant for duplex `Stream` / `OutputStream`, `0` or unused for input-only).
- **Why is it in the signature if unused?**
  - Same reason as `frames`: PortAudio/`sounddevice` unconditionally passes all 4 positional arguments.
- **When *would* a program use `time_info`?**
  - Synchronizing audio with video frames, measuring exact hardware capture latency (`time_info.currentTime - time_info.inputBufferAdcTime`), or aligning timestamps across multiple streams.

> **Python Style Tip for Students:**
> Because `frames` and `time_info` are required by the API contract but unused inside this function, Python developers often prefix unused positional parameters with an underscore:
> ```python
> def callback(indata, _frames, _time_info, status):
> ```
> This immediately tells anyone reading the code: *"These parameters are intentionally unused; they exist solely to satisfy `sounddevice`'s callback signature."*

#### 4. `status` (`sd.CallbackFlags`)
- An object representing bitflags reported by PortAudio if anything went wrong since the last callback.
- It implements `__bool__`, evaluating to `False` during normal operation and `True` if any error/warning flag is set:
  - `status.input_overflow`: Audio arrived from the microphone faster than callbacks consumed it (samples were dropped).
  - `status.input_underflow`: Input buffer ran dry (rare on pure input streams).
  - `status.output_overflow` / `status.output_underflow` / `status.priming_output`: Output-stream flags.
- In your code:
  ```python
  if status:
      overflow_count += 1
      print(f"[audio status] {status}  (total: {overflow_count})", file=sys.stderr)
  ```
  *(Teaching note: Technically, even `print(..., file=sys.stderr)` performs I/O, which shouldn't happen on every single frame—but because `if status:` only triggers when an error already happened, it's a very practical diagnostic compromise.)*

---

## 4. Deep Dive: The VAD State Machine Inside `callback`

Let's trace lines 122–133 carefully:

```python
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
```

### Step-by-Step State Transitions

1. **`event = vad_iterator(audio_chunk, return_seconds=False)`**:
   - Feeds the 512-sample chunk into Silero VAD.
   - Returns `None` if there is no state transition, `{'start': <sample_idx>}` when speech begins, or `{'end': <sample_idx>}` when `MIN_SILENCE_MS` (500 ms) of silence follows speech.
   - `return_seconds=False` returns sample indices instead of seconds (though here the code only checks key presence `"start" in event` / `"end" in event`).

2. **Idle / Silence (`in_speech == False`, `event is None`)**:
   - `if in_speech:` is `False` → nothing appended.
   - `if event:` is `False` → nothing happens. Audio chunk is discarded.

3. **Speech Starts (`in_speech == False`, `event == {'start': ...}`)**:
   - `if in_speech:` is `False` → skipped.
   - `"start" in event and not in_speech` is `True`:
     - Sets `in_speech = True`.
     - Initializes `speech_buffer = [audio_chunk]` (the trigger chunk is placed in the list **exactly once**).

4. **Ongoing Speech (`in_speech == True`, `event is None`)**:
   - `if in_speech:` is `True` → appends `audio_chunk` to `speech_buffer`.

5. **Speech Ends (`in_speech == True`, `event == {'end': ...}`)**:
   - `if in_speech:` is `True` → appends this final chunk first.
   - `"end" in event and in_speech` is `True`:
     - Sets `in_speech = False`.
     - `np.concatenate(speech_buffer)` merges the list of `(512,)` arrays into one contiguous 1D `float32` array of shape `(N * 512,)`.
     - Resets `speech_buffer = []`.
     - `segment_queue.put(segment)` hands the completed audio segment off to the worker thread without blocking.

### Subtle Engineering Insight (Great for Advanced Students)
Notice what happens with `SPEECH_PAD_MS = 200` here:
- `VADIterator` adjusts the **reported timestamp** `event['start']` backward by `speech_pad_ms`, *not* the raw audio samples you collect in your Python list `speech_buffer`!
- Because `speech_buffer = [audio_chunk]` only starts saving chunks **at the moment `"start"` fires**, the first ~200 ms of soft consonant onset *before* the threshold trigger is not in `speech_buffer` unless you keep a small rolling pre-roll buffer (e.g., `collections.deque(maxlen=7)` for `7 × 32 ms = 224 ms`).
- Meanwhile, at the **end**, `MIN_SILENCE_MS = 500` means you already record 500 ms of trailing audio before `"end"` fires!

---

## 5. Main Loop, Graceful Shutdown & Entry Point

```python
        try:
            while True:
                sd.sleep(1000)
        except KeyboardInterrupt:
            print("\nStopping...")
            segment_queue.put(None)
            worker.join(timeout=5)
            print("Stopped.")


if __name__ == "__main__":
    main()
```

- **`while True: sd.sleep(1000)`**:
  - Keeps the main thread alive inside the `with sd.InputStream(...)` block.
  - `sd.sleep(1000)` sleeps for `1000` **milliseconds** (1 second)—using `0%` CPU instead of a busy `while True: pass` loop.
- **`except KeyboardInterrupt:`**:
  - Catches `Ctrl+C` cleanly instead of printing a traceback.
  - `segment_queue.put(None)` sends the sentinel value to wake up `worker_loop` and tell it to exit after finishing pending items.
  - `worker.join(timeout=5)` waits up to 5 seconds for the worker thread to finish transcribing any segment currently in progress before exiting the `with` block and terminating.
- **`if __name__ == "__main__": main()`**:
  - Standard Python module guard: runs `main()` only when executed directly (`python3 script.py`), not if another script imports functions like `transcribe_wav` from it.

---

## 6. Classroom Lesson & Exercise Ideas for Your Students

Here are 4 targeted mini-exercises you can give students based on real details in this file:

2. **Signature & Unused Parameters**: *"Why do `frames` and `time_info` appear in `def callback(indata, frames, time_info, status):` if they are never referenced inside the function? How should you rename them per PEP 8 / Python conventions?"*
3. **Producer–Consumer Stress Test**: *"Add `time.sleep(0.1)` inside `callback` and observe `overflow_count`. Explain why 100 ms breaks a 32 ms audio block schedule."*
4. **Spotting Subtle Bugs in Production Code**: Have students find the 2 subtle edge cases in the script:
   - If `transcribe_wav(tmp.name)` throws an exception, `os.unlink(tmp.name)` is skipped (missing `try...finally`).
   - Empty transcriptions (`""`) are printed as blank lines because `""` is not in `avoid`.
5. **Pre-Roll Ring Buffer Challenge**: *"Modify `callback` using `collections.deque(maxlen=...)` so `SPEECH_PAD_MS` (200 ms) of audio **before** the VAD `'start'` trigger is actually included in `speech_buffer`."*
