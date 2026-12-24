# Installation

Part 1 — Parakeet TDT 0.6B v3 (Q8_0)

Build the runtime:

bash  
python3 -m venv ~/parakeet.cpp/venv
cd ~  
git clone --recursive https://github.com/mudler/parakeet.cpp 
cd parakeet.cpp  
cmake -B build -DPARAKEET_BUILD_CLI=ON  
cmake --build build -j$(nproc)  

Download the exact Q8_0 weights  

bash  
source ~/parakeet.cpp/venv/bin/activate   
pip install -U "huggingface_hub[cli]"    
mkdir -p models    
hf download mudler/parakeet-cpp-gguf tdt-0.6b-v3-q8_0.gguf --local-dir models/    

Sanity check:  

bash  
build/examples/cli/parakeet-cli transcribe \  
    --model models/tdt-0.6b-v3-q8_0.gguf \  
    --input /tmp/test.wav \  
    --lang it  
