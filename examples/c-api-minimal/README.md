# Minimal C API Example (`voxnexus-c-api-minimal`)

Demonstrates drop-in `sherpa-mnn/c-api/c-api.h` usage for both streaming (`60 ms` chunks) and one-shot offline recognition using a single MNN Zipformer2-Transducer model directory.

## Build Against Prebuilt SDK

```bash
cmake -S . -B build -DVOXNEXUS_SDK_DIR=/path/to/VoxNexus-sherpa-mnn-sdk
cmake --build build -j
./build/voxnexus-c-api-minimal /path/to/VoxNexus-ASR-zh /path/to/sample_16k.wav streaming
./build/voxnexus-c-api-minimal /path/to/VoxNexus-ASR-en /path/to/sample_16k.wav offline
```
