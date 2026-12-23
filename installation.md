# Installation

Part 1 — Parakeet TDT 0.6B v3 (Q8_0)

Build the runtime:

bash
cd ~
git clone https://github.com/mudler/parakeet.cpp
cd parakeet.cpp
cmake -B build -DPARAKEET_BUILD_CLI=ON
cmake --build build -j$(nproc)

Download the exact Q8_0 weights (this is the real filename on the hub — confirmed 940.7 MB):

bash
source ~/whisper.cpp/venv/bin/activate   # reuse the venv you already made
pip install -U "huggingface_hub[cli]"
mkdir -p models
huggingface-cli download mudler/parakeet-cpp-gguf tdt-0.6b-v3-q8_0.gguf --local-dir models/

Sanity check:

bash
build/examples/cli/parakeet-cli transcribe \
    --model models/tdt-0.6b-v3-q8_0.gguf \
    --input /tmp/test.wav \
    --lang it
