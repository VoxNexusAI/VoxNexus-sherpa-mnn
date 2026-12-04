<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/voxnexus-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/voxnexus-logo-light.svg">
    <img alt="VoxNexus" src="assets/voxnexus-logo-light.svg" width="176">
  </picture>
  <p align="center">
    <a href="https://github.com/VoxNexusAI"><img src="https://img.shields.io/badge/GitHub-Code-eaeaea?logo=github&logoColor=white" alt="GitHub" height="20"></a>
    <a href="https://huggingface.co/voxnexusai"><img src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&logoColor=white" alt="Hugging Face" height="20"></a>
    <br>
    <a href="https://discord.gg/cA7wdr5uM"><img src="https://img.shields.io/badge/Discord-Join-eaeaea?logo=discord&logoColor=white" alt="Discord" height="20"></a>
    <a href="https://x.com/VoxNexusAI"><img src="https://img.shields.io/badge/X-%40VoxNexusAI-eaeaea?logo=x&logoColor=white" alt="X" height="20"></a>
    <a href="https://www.linkedin.com/company/voxnexus-ai/posts/"><img src="https://img.shields.io/badge/LinkedIn-Updates-0A66C2?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0xOSAzYTIgMiAwIDAgMSAyIDJ2MTRhMiAyIDAgMCAxLTIgMkg1YTIgMiAwIDAgMS0yLTJWNWEyIDIgMCAwIDEgMi0yaDE0bS0uNSAxNS41di01LjNhMy4yNiAzLjI2IDAgMCAwLTMuMjYtMy4yNmMtLjg1IDAtMS44NC41Mi0yLjI4IDEuM3YtMS4xMWgtMi43OXY4LjM3aDIuNzl2LTQuOTNjMC0uNzcuNjItMS40IDEuMzktMS40YTEuNCAxLjQgMCAwIDEgMS40IDEuNHY0LjkzaDIuNzVNNi44OCA4LjU2YTEuNjggMS42OCAwIDAgMCAxLjY4LTEuNjhjMC0uOTMtLjc1LTEuNjktMS42OC0xLjY5YTEuNjkgMS42OSAwIDAgMC0xLjY5IDEuNjljMCAuOTMuNzYgMS42OCAxLjY5IDEuNjhtMS4zOSA5Ljk0di04LjM3SDUuNXY4LjM3aDIuNzd6Ii8%2BPC9zdmc%2B" alt="LinkedIn" height="20"></a>
  </p>
  <p align="center">
    <a href="https://www.voxnexus.ai">Website</a> ·
    <a href="https://huggingface.co/spaces/voxnexusai/voxnexus-asr-demo">Live&nbsp;Demo</a> ·
    <a href="https://github.com/VoxNexusAI/VoxNexus-sherpa-mnn">C/C++&nbsp;Engine</a> ·
    <a href="https://github.com/VoxNexusAI/VoxNexus-ASR-Demo">Client&nbsp;Demos</a> ·
    <a href="https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1">Chinese&nbsp;Model</a> ·
    <a href="https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1">English&nbsp;Model</a> ·
    <a href="https://voxnexus.ai/community-license/register">Commercial&nbsp;License</a>
  </p>
</div>

# VoxNexus-sherpa-mnn

**Ultra-lightweight, zero-custom-op, cross-platform streaming and offline speech recognition (ASR) inference runtime built on top of `alibaba/MNN 3.6.2` and `sherpa-mnn`.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MNN](https://img.shields.io/badge/MNN-3.6.2_Compatible-brightgreen)](https://github.com/alibaba/MNN)
[![Platforms](https://img.shields.io/badge/Platforms-Android_%7C_iOS_%7C_Linux_%7C_macOS_%7C_Windows-informational)](#52-building-from-source-across-platforms)
[![Live Demo](https://img.shields.io/badge/%F0%9F%8E%99%EF%B8%8F_HF_Space-voxnexus--asr--demo-yellow)](https://huggingface.co/spaces/voxnexusai/voxnexus-asr-demo)

- **Live Interactive Web Space**: <https://huggingface.co/spaces/voxnexusai/voxnexus-asr-demo>
- **Chinese Edge Model (`29.51 MiB` zip)**: <https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1>
- **English Edge Model (`24.50 MiB` zip)**: <https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1>
- **Multi-Platform Client Demos (`Android` / `iOS` / `macOS` / `Windows` / `Linux` / `Self-Hosted Web`)**: <https://github.com/VoxNexusAI/VoxNexus-ASR-Demo>
- **Commercial License Registration**: <https://voxnexus.ai/community-license/register>

> **Zero Bundled Model Weights**: This repository and its prebuilt SDK release tarballs contain Apache-2.0 inference engine code, headers, and binaries only. Official 8-bit quantized `.mnn` ASR model packages are distributed via gated Hugging Face repositories (free for evaluation and research; quick registration required before commercial deployment).

---

## 1. Overview & Key Features

**`VoxNexus-sherpa-mnn`** is an edge-optimized C/C++ speech recognition runtime targeting mobile SoCs, embedded Linux devices, and high-density CPU containers. It preserves **100% binary compatibility with standard `MNNConvert 3.6.2` `.mnn` models** and **100% drop-in C/C++ ABI compatibility** with `sherpa-mnn/c-api/c-api.h` and `sherpa-mnn/c-api/cxx-api.h`, while eliminating redundant graph parsing, heap allocations, and per-chunk state concatenation bottlenecks in streaming transducer inference.

### Key Highlights

1. **Substantial Edge Speedups & Memory Savings with Lossless Accuracy**  
   Compared against upstream `alibaba/MNN 3.6.2 + sherpa-mnn`, `VoxNexus-sherpa-mnn` reduces **streaming and offline real-time factor (RTF) by `27.1% - 58.3%`**, **cold model load latency by `58.0% - 74.6%`**, and **peak physical memory footprint by `27.5% - 59.3%`** across 7 hardware tiers with lossless recognition accuracy.
2. **Unified Dual-Mode & Dedicated Full-Context Offline Execution**  
   A single `VoxNexus-ASR-zh-28M-v1` or `VoxNexus-ASR-en-24M-v1` streaming model directory (`mnn/`) powers both **low-latency `60 ms` chunked streaming transcription** and **whole-utterance / Silero VAD-segmented offline transcription** without duplicate on-device weights, while `v0.1.1+` also natively accelerates dedicated **full-context non-streaming Zipformer2-Transducer (`mnn-offline/`, `OfflineTransducer`)** graphs with automatic CLI model-graph routing.
3. **Four Core Zero-Custom-Op Architectural Optimizations (Streaming & `OfflineTransducer`)**
   - **Header-Only FlatBuffer Metadata Inspection (`Module::extractInfo`) + POSIX `mmap` (`MappedFile`)**: Reads input/output tensor names and graph metadata directly from the FlatBuffer root table in microseconds, eliminating duplicate full-graph `Module::load` probes during both `OnlineRecognizer` and `OfflineRecognizer` initialization, mapping `.mnn` files read-only via `mmap` / Android `AAsset_getBuffer`, and borrowing read-only FlatBuffer storage (`BufferStorage`) during weight pre-rearrangement.
   - **Zero-Reallocation Single-Stream State Reuse & Zero-Copy Offline Sequence Framing (`batch_size == 1`)**: Bypasses 124 per-chunk `Cat` and `Unbind` tensor clones in Streaming Zipformer2 and eliminates redundant `PadSequence` / `PackPaddedSequence` transposes and frame copies in single-utterance `OfflineTransducer` decoding.
   - **Stateless Decoder Context-Suffix Cache (`DecoderOutCache`) + Fixed-Shape Joiner**: Caches decoder embeddings keyed by the `context_size` token suffix across both streaming and offline transducer decoders so `decoder.mnn` runs only when a new token suffix appears, while maintaining persistent `[max_active_paths, dim]` joiner buffers to eliminate `MNN::Session::resize()` churn.
   - **Single-Pass ARM NEON `RowLogSumExpTopK` Beam Search + Runtime ThreadPool Activation**: Replaces repeated full-vocabulary copies, scalar `LogSoftmax` passes, and `std::partial_sort` with a single read-only ARM NEON scan (AArch64 + ARMv7 NEON + portable scalar fallback) alongside chunk/utterance-scoped `Executor::RuntimeManager::activte()` thread-pool guards.
4. **Broad Cross-Platform Coverage & Android 15+ 16 KB Page Alignment**  
   Ships 10 prebuilt SDK packages across `Linux` (`x86_64` AVX-512/AVX2 & `arm64` AArch64), `macOS` (`arm64` Apple Silicon & `x86_64` Intel), `Windows` (`x86_64` PE64 DLL/EXE/static), `Android` (`arm64-v8a`, `armeabi-v7a`, and `x86_64`, with `-Wl,-z,max-page-size=16384` 16 KB page alignment on 64-bit ABIs for Android 15+), and `iOS` (`arm64` static SDK + universal `VoxNexusSherpaMnn.xcframework` covering `ios-arm64` device and `ios-arm64_x86_64-simulator`).

---

## 2. Measured Performance & Accuracy

> **Benchmark Methodology**: Every number below comes from isolated cold-process runs on physical devices and production containers. Mobile benchmarks run in foreground scheduling groups; streaming benchmarks feed `16 kHz` mono PCM audio in `60 ms` (`960`-sample) chunks using `modified_beam_search` (`max_active_paths=4`, `blank_penalty=0.6` for Chinese and `0.0` for English).

### 2.1 7-Platform Cold-Process Latency & Memory Benchmark vs. Upstream `alibaba/MNN 3.6.2 + sherpa-mnn`

- **Evaluated Model**: `VoxNexus-ASR-zh-28M-v1` (`MNNConvert 3.6.2 --weightQuantBits 8`, `32.5 MiB` unzipped `.mnn` graphs, `29.51 MiB` `.zip` bundle)
- **Latency Test Corpus**: 100 utterances from the public `AISHELL-1` test split (`496.38 s` total speech)

| Hardware Platform (Device / SoC / OS) | Threads | Stream RTF (`60 ms`)<br>`Upstream -> VoxNexus` | Offline Sync RTF<br>`Upstream -> VoxNexus` | Cold Model Load<br>`Upstream -> VoxNexus` | Engine Peak Phys / HWM<br>`Upstream -> VoxNexus` |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Apple Silicon (`macOS arm64`)** | `2T` | `0.0163 -> 0.0108` (**`-33.7%`**) | `0.0160 -> 0.0109` (**`-32.1%`**) | `144.0 -> 36.5 ms` (**`-74.6%`**) | `188.1 -> 76.4 MiB` (**`-59.3%`**) |
| **iPhone 16 Pro** (`Apple A18 Pro 3nm`, iOS 26.5 `arm64`) | `2T` | `0.0172 -> 0.0126` (**`-27.1%`**) | `0.0182 -> 0.0131` (**`-27.7%`**) | `149.2 -> 49.9 ms` (**`-66.6%`**) | `191.9 -> 82.3 MiB` (**`-57.1%`**) |
| **Galaxy S25 Ultra** (`Snapdragon 8 Elite 3nm`, Android 15 `arm64-v8a`) | `2T` | `0.0219 -> 0.0138` (**`-36.8%`**) | `0.0263 -> 0.0141` (**`-46.3%`**) | `153.6 -> 56.7 ms` (**`-63.1%`**) | `118.8 -> 72.2 MiB` (**`-39.3%`**) |
| **Google Pixel 8** (`Tensor G3 4nm`, Android 14 `arm64-v8a`) | `4T` | `0.0601 -> 0.0251` (**`-58.3%`**) | `0.0633 -> 0.0324` (**`-48.9%`**) | `295.1 -> 108.6 ms` (**`-63.2%`**) | `126.1 -> 80.6 MiB` (**`-36.1%`**) |
| **TECNO CN7c** (`Dimensity 7300 4nm`, Android 16 `arm64-v8a`) | `4T` | `0.0710 -> 0.0399` (**`-43.8%`**) | `0.0707 -> 0.0382` (**`-45.9%`**) | `320.3 -> 128.3 ms` (**`-59.9%`**) | `131.9 -> 95.7 MiB` (**`-27.5%`**) |
| **Motorola Moto G05** (`Helio G81 12nm`, Android 15 `arm64-v8a`) | `2T` | `0.2107 -> 0.1311` (**`-37.8%`**) | `0.2097 -> 0.1375` (**`-34.4%`**) | `743.4 -> 312.4 ms` (**`-58.0%`**) | `132.7 -> 89.1 MiB` (**`-32.9%`**) |
| **TECNO POP 7** (`UNISOC SC9863A 28nm A55`, 2GB RAM, Android 12 Go `armeabi-v7a`) | `4T` | `0.6231 -> 0.3888` (**`-37.6%`**) | `0.6268 -> 0.3856` (**`-38.5%`**) | `1,721.6 -> 720.6 ms` (**`-58.1%`**) | `113.2 -> 64.0 MiB` (**`-43.4%`**) |

### 2.2 Percentile Latency & Comparison vs. `sherpa-onnx v2.0.2` (`ONNX Runtime 1.28.2`)

Measured on the same 6 mobile devices (`AISHELL-100`). Stripped native runtime binary size is **`3.00 - 4.89 MB`** for `VoxNexus-sherpa-mnn` vs. **`19.0 - 27.3 MB`** for `ONNX Runtime`:

| Mobile Device | `VoxNexus` Active Chunk `P50 / P95` | `VoxNexus` Finalize `P50 / P95` | `VoxNexus` Offline Utt `P50 / P95` | `sherpa-onnx` Zipformer-Small CTC (`23M` INT8) | `sherpa-onnx` Xiaomi Zipformer (`35M` INT8) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **iPhone 16 Pro (`2T`)** | `11.1 / 13.2 ms` | `10.0 / 19.5 ms` | `59.3 / 98.9 ms` | Stream RTF `0.0137` · Load `271.2 ms` | Stream RTF `0.0305` · Load `583.9 ms` |
| **Galaxy S25 Ultra (`2T`/`4T`)** | `12.1 / 15.7 ms` | `10.3 / 19.9 ms` | `65.9 / 104.0 ms` | Stream RTF `0.0161` · Load `445.8 ms` | Stream RTF `0.0431` · Load `1.02 s` |
| **Google Pixel 8 (`4T`)** | `22.3 / 28.9 ms` | `18.5 / 35.8 ms` | `165.7 / 257.3 ms` | Stream RTF `0.0321` · Load `932.0 ms` | Stream RTF `0.1483` · Load `2.06 s` |
| **TECNO CN7c (`4T`)** | `34.3 / 52.1 ms` | `27.6 / 51.7 ms` | `182.9 / 271.9 ms` | Stream RTF `0.0404` · Load `1.45 s` | Stream RTF `0.0831` · Load `3.35 s` |
| **Moto G05 (`2T`)** | `116.3 / 155.0 ms` | `97.2 / 182.3 ms` | `0.59 / 1.16 s` | Stream RTF `0.1326` · Load `4.12 s` | Stream RTF `0.2573` · Load `9.87 s` |
| **TECNO POP 7 (`4T`, 32-bit Go)** | `341.1 / 440.2 ms` | `293.5 / 550.6 ms` | `1.82 / 2.76 s` | Stream RTF `0.3525` · Load `11.25 s` | Stream RTF `0.6946` · Load `26.73 s` |

### 2.3 Cloud Container (`linux-x86_64` 2 vCPU) Benchmark & Official Model Specifications

Verified on Hugging Face Spaces `cpu-basic` (`linux-x86_64`, `2 vCPU` quota, `2` worker threads, `4.00 s` `16 kHz` Chinese and English speech samples with `Silero VAD` enabled), alongside official [`Open VN`](https://github.com/VoxNexusAI/voxnexus-asr-bench) accuracy from the VoxNexus ASR technical report:

| Official Model Repository | Params / Vocab | MNN W8 Footprint | Stream Latency (`RTF`) | Offline Latency (`RTF`) | Speed & Size Advantage vs. Baselines | Official `Open VN` Accuracy |
| --- | :---: | :---: | :---: | :---: | --- | --- |
| **[`VoxNexus-ASR-zh-28M-v1`](https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1)** | `28.9M` (`vocab=3,000`) | `29.51 MiB` (`.zip`)<br>`32.5 MiB` (`.mnn`) | **`232.3 ms`**<br>(`RTF 0.0581`) | **`242.0 ms`**<br>(`RTF 0.0605`) | **`3.36x` faster & `7.7x` smaller** than `FunASR Streaming Paraformer INT8` (`781.5 ms`, `226.2 MiB`); **`1.90x` faster** than reference FP32 ONNX (`441.9 ms`) | **`11.35%` offline / `12.76%` streaming (`0.96 s`) CER** on `Open VN` Mandarin (`380.0 h`, 20 sets) |
| **[`VoxNexus-ASR-en-24M-v1`](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1)** | `24.3M` (`vocab=756`) | `24.50 MiB` (`.zip`)<br>`26.6 MiB` (`.mnn`) | **`247.7 ms`**<br>(`RTF 0.0619`) | **`278.1 ms`**<br>(`RTF 0.0695`) | **`1.37x` faster & `2.8x` smaller** than `Streaming Zipformer-2025 EN Kroko` (`338.7 ms`, `67.8 MiB`) with shared `Silero VAD` | **`11.81%` offline / `13.09%` streaming (`0.96 s`) WER** on `Open VN` English (`865.6 h`, 27 sets); **`7.98%` / `8.94%` WER** on Open ASR Leaderboard (7 sets) |

---

## 3. Ecosystem & Cross-Repo Dependencies

`VoxNexus-sherpa-mnn` serves as the core C/C++ inference foundation powering the CLI benchmark tool, the 6-platform client reference applications (`Android`, `iOS`, `macOS`, `Windows`, `Linux`, and `Self-Hosted Web`), and the interactive Hugging Face evaluation Space:

```mermaid
flowchart TD
    REG["Commercial License Portal (voxnexus.ai/community-license/register)"]
    HF_ZH["HF Model: voxnexusai/VoxNexus-ASR-zh-28M-v1 (29.51 MiB .zip + .mnn/.onnx)"]
    HF_EN["HF Model: voxnexusai/VoxNexus-ASR-en-24M-v1 (24.50 MiB .zip + .mnn/.onnx)"]
    ENG["C/C++ Runtime: VoxNexusAI/VoxNexus-sherpa-mnn v0.1.1 (MNN 3.6.2 + Silero VAD + CLI + 10 SDKs)"]
    DEMO["Client Demos: VoxNexusAI/VoxNexus-ASR-Demo v0.1.0+ (Android / iOS / macOS / Win / Linux / Self-Hosted Web)"]
    SPC["Web Space: VoxNexusAI/VoxNexus-ASR-Space -> voxnexusai/voxnexus-asr-demo (ctypes + Arena)"]

    REG -. "Gated Access & Commercial Registration" .-> HF_ZH
    REG -. "Gated Access & Commercial Registration" .-> HF_EN
    HF_ZH == "encoder/decoder/joiner.mnn + tokens.txt" ==> ENG
    HF_EN == "encoder/decoder/joiner.mnn + tokens.txt" ==> ENG
    ENG == "Prebuilt SDKs across Android / iOS / macOS / Win / Linux" ==> DEMO
    ENG == "linux-x64 libMNN.so + libsherpa-mnn-c-api.so" ==> SPC
    HF_ZH == "1-File .zip Import / HF_TOKEN" ==> DEMO
    HF_EN == "1-File .zip Import / HF_TOKEN" ==> DEMO
    HF_ZH == "Read-Only Volume /models/vox-asr-zh" ==> SPC
    HF_EN == "Read-Only Volume /models/vox-asr-en" ==> SPC
```

### Component & Version Dependency Matrix

| Ecosystem Layer | Repository / Resource | Version | Artifacts & Sizes | Upstream Dependency & Integration Link | License |
| --- | --- | :---: | --- | --- | --- |
| **1. C/C++ Inference Runtime (This Repo)** | [`VoxNexusAI/VoxNexus-sherpa-mnn`](https://github.com/VoxNexusAI/VoxNexus-sherpa-mnn) | `v0.1.1` | 10 prebuilt SDKs: `linux-x64` (`8.98 MB`), `linux-arm64` (`8.26 MB`), `macos-arm64` (`6.39 MB`), `macos-x64` (`7.47 MB`), `windows-x64` (`9.58 MB`), `android-arm64-v8a` (`7.77 MB`), `android-armeabi-v7a` (`7.06 MB`), `android-x86_64` (`8.08 MB`), `ios-arm64` (`4.39 MB`), `ios-xcframework` (`13.36 MB`) | Optimized `alibaba/MNN 3.6.2` (`third_party/MNN`) + `sherpa-mnn` (`v1.10.46` C API compatible) | Apache-2.0 |
| **2. Chinese Edge Model Weights** | [`voxnexusai/VoxNexus-ASR-zh-28M-v1`](https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1) | `v1` | Streaming (`mnn/`) & Full-Context Offline (`mnn-offline/`) W8 `.mnn` + FP32 `.onnx` | Exported via standard `MNNConvert 3.6.2 --weightQuantBits 8`; pulled via `./scripts/download-hf-model.sh zh [--variant streaming\|offline]` | VoxNexus ASR Community 1.0 |
| **3. English Edge Model Weights** | [`voxnexusai/VoxNexus-ASR-en-24M-v1`](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1) | `v1` | Streaming (`mnn/`) & Full-Context Offline (`mnn-offline/`) W8 `.mnn` + FP32 `.onnx` | Exported via standard `MNNConvert 3.6.2 --weightQuantBits 8`; pulled via `./scripts/download-hf-model.sh en [--variant streaming\|offline]` | VoxNexus ASR Community 1.0 |
| **4. Voice Activity Detector** | [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) | `v4/v5` | `silero_vad.mnn` (`2.31 MB` release asset) | Open-source Silero VAD exported to MNN 3.6.2; staged via `--with-vad` or `fetch-prebuilt-sdk.sh` | MIT |
| **5. Multi-Platform Client Demos** | [`VoxNexusAI/VoxNexus-ASR-Demo`](https://github.com/VoxNexusAI/VoxNexus-ASR-Demo) | `v0.1.0` | Native apps (`Android`, `iOS`, `macOS`, `Windows`, `Linux`) + Self-Hosted Web Studio | Each platform directory (`android/`, `ios/`, `macos/`, `windows/`, `linux/`, `web/`) stages `v0.1.0` prebuilt SDKs via `./scripts/fetch-prebuilt-sdk.sh` | Apache-2.0 |
| **6. Web Evaluation Space** | [`VoxNexusAI/VoxNexus-ASR-Space`](https://github.com/VoxNexusAI/VoxNexus-ASR-Space)<br>[`voxnexusai/voxnexus-asr-demo`](https://huggingface.co/spaces/voxnexusai/voxnexus-asr-demo) | `v0.1.0` | `voxnexus_mnn_wrapper.py` + `runtime/linux-x64/` | Python `ctypes` binding to `linux-x64` `libMNN.so` and `libsherpa-mnn-c-api.so` | Apache-2.0 |
| **7. Commercial Registration Portal** | [`voxnexus.ai/community-license/register`](https://voxnexus.ai/community-license/register) | — | Instant commercial registration | Complete registration on the website or via the Hugging Face gated model form before commercial use | Community 1.0 |

---

## 4. 5-Minute Step-by-Step Quick Start

Run the single-line commands below on **Linux (`x86_64`)** or **macOS (`Apple Silicon arm64`)** to download the quantized weights, grab or build the runtime, and verify both streaming and offline recognition.

### Step 1: Unlock Gated Access & Download Official Model Weights

1. Visit [`voxnexusai/VoxNexus-ASR-zh-28M-v1`](https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1) or [`voxnexusai/VoxNexus-ASR-en-24M-v1`](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1) in your browser and submit the registration form to unlock instant access.
2. Create a Hugging Face User Access Token (`Read` scope) at [`huggingface.co/settings/tokens`](https://huggingface.co/settings/tokens) and export `export HF_TOKEN=hf_xxx`.
3. Clone this repository and download the `.mnn` model weights (pass `--with-vad` to fetch `silero_vad.mnn` as well):

```bash
git clone https://github.com/VoxNexusAI/VoxNexus-sherpa-mnn.git && cd VoxNexus-sherpa-mnn
```

```bash
# Default (--variant streaming): downloads dual-mode streaming weights (mnn/*)
./scripts/download-hf-model.sh zh --token "$HF_TOKEN" --out-dir ./models/zh --with-vad
./scripts/download-hf-model.sh en --token "$HF_TOKEN" --out-dir ./models/en --with-vad

# Optional (--variant offline / --offline): downloads full-context non-streaming weights (mnn-offline/*)
./scripts/download-hf-model.sh zh --variant offline --token "$HF_TOKEN" --out-dir ./models/zh-offline --with-vad
./scripts/download-hf-model.sh en --variant offline --token "$HF_TOKEN" --out-dir ./models/en-offline --with-vad
```

*(If your token has not unlocked the gated model repository yet, `download-hf-model.sh` catches HTTP `401`/`403` and prints step-by-step instructions.)*

### Step 2: Download Prebuilt SDK Tarball (or Build Locally)

- **Option A — Extract Official Prebuilt Release (`v0.1.1`)**:
  - **macOS Apple Silicon (`arm64`) / Intel (`x86_64`)**:
    ```bash
    curl -fLO https://github.com/VoxNexusAI/VoxNexus-sherpa-mnn/releases/download/v0.1.1/VoxNexus-sherpa-mnn-v0.1.1-macos-arm64.tar.gz && tar -xzf VoxNexus-sherpa-mnn-v0.1.1-macos-arm64.tar.gz
    ```
    *(For Intel Macs, substitute `macos-x64`.)*
  - **Linux (`x86_64` / `arm64`, Ubuntu 22.04+ / glibc 2.35+)**:
    ```bash
    curl -fLO https://github.com/VoxNexusAI/VoxNexus-sherpa-mnn/releases/download/v0.1.1/VoxNexus-sherpa-mnn-v0.1.1-linux-x64.tar.gz && tar -xzf VoxNexus-sherpa-mnn-v0.1.1-linux-x64.tar.gz
    ```
    *(For ARM64 Linux servers/SBCs, substitute `linux-arm64`; for Windows `x86_64`, download `VoxNexus-sherpa-mnn-v0.1.1-windows-x64.tar.gz`.)*

- **Option B — Build from Source in One Command (outputs to `build/<platform>/sdk/`)**:
  - **macOS (`arm64` / `x86_64`)**: `./scripts/build-macos-arm64.sh` or `./scripts/build-macos-x64.sh`
  - **Linux (`x86_64` / `arm64`)**: `./scripts/build-linux-x64.sh` or `./scripts/build-linux-arm64.sh`

### Step 3: Run Streaming & Offline Recognition (`voxnexus-sherpa-mnn-cli`)

Pass any `16 kHz` mono WAV clip to run `60 ms` real-time streaming simulation or offline recognition (reporting cold load time, first-token latency, RTF, and peak RSS/PSS memory). In `--mode offline`, `voxnexus-sherpa-mnn-cli` automatically inspects `encoder.mnn` via `Module::extractInfo` and routes full-context `mnn-offline/` directories directly to `SherpaMnnOfflineRecognizer` (`OfflineTransducer`), while running dual-mode `mnn/` directories in one-shot / VAD-segmented mode:

```bash
# Streaming mode (60 ms chunks on mnn/)
./build/macos-arm64/sdk/bin/voxnexus-sherpa-mnn-cli --mode streaming --model-dir ./models/zh --wav /path/to/zh_16k.wav --threads 2

# Offline mode (works out of the box with BOTH ./models/zh-offline [full-context] and ./models/zh [streaming])
./build/macos-arm64/sdk/bin/voxnexus-sherpa-mnn-cli --mode offline --model-dir ./models/zh-offline --wav /path/to/zh_16k.wav --threads 2 --json
./build/macos-arm64/sdk/bin/voxnexus-sherpa-mnn-cli --mode offline --model-dir ./models/en --wav /path/to/en_16k.wav --threads 2 --json
```

*(On Linux or when using an extracted prebuilt tarball, replace the binary path with `./build/linux-x64/sdk/bin/voxnexus-sherpa-mnn-cli` or `./VoxNexus-sherpa-mnn-v0.1.1-linux-x64/bin/voxnexus-sherpa-mnn-cli`.)*

---

## 5. Detailed Build, CLI, API & Model Guide

### 5.1 Repository Structure

```text
VoxNexus-sherpa-mnn/
├── CMakeLists.txt                     # Top-level CMake entry for CLI & examples (shared or static SDK linking)
├── cli/
│   └── voxnexus-sherpa-mnn-cli.cc     # Unified streaming/offline CLI & telemetry benchmark runner
├── examples/
│   ├── c-api-minimal/                 # Minimal pure-C streaming & offline example (main.c)
│   └── android-jni-minimal/           # Minimal Android JNI + Kotlin template (shared .so or static .a)
├── scripts/
│   ├── download-hf-model.sh           # Gated Hugging Face model downloader with HTTP 401/403 guidance
│   ├── build-linux-x64.sh             # Linux x86_64 turnkey build (shared .so + static .a + CLI)
│   ├── build-linux-arm64.sh           # Linux arm64 / aarch64 turnkey build (ARMv8.2 .so + .a + CLI)
│   ├── build-macos-arm64.sh           # macOS Apple Silicon turnkey build (.dylib + .a + CLI)
│   ├── build-macos-x64.sh             # macOS Intel x86_64 turnkey build (.dylib + .a + CLI)
│   ├── build-windows-x64.sh           # Windows x86_64 MinGW-w64 cross/native build (.dll + .a + CLI .exe)
│   ├── build-android-arm64-shared.sh  # Android arm64-v8a turnkey build (16 KB page-aligned .so + .a)
│   ├── build-android-armv7-shared.sh  # Android armeabi-v7a 32-bit NEON build (.so + .a)
│   ├── build-android-x86_64-shared.sh # Android x86_64 emulator build (16 KB page-aligned .so + .a)
│   ├── build-ios-arm64.sh             # iOS arm64 device static SDK build (ARMv8.2 ASM enabled)
│   └── build-ios-xcframework.sh       # Apple XCFramework build (ios-arm64 + ios-arm64_x86_64-simulator)
├── sherpa-mnn/                        # Optimized sherpa-mnn C++ core and C/C++ API headers
├── third_party/MNN/                   # MNN 3.6.2 engine with zero-copy FlatBuffer/mmap loader optimizations
├── licenses/mnn-sherpa-third-party.txt # Full third-party open-source license texts
├── NOTICE                             # Upstream attributions and architectural modification summary
└── CHANGELOG.md                       # Release history
```

### 5.2 Building from Source Across Platforms

#### Prerequisites
- **Common**: `CMake >= 3.14`, C++17 compiler (`GCC` or `Clang`), and `make` / `ninja`
- **Android Cross-Compilation**: Android NDK `r27c` (`27.2.12479018` or compatible, set via `ANDROID_NDK`)
- **iOS / XCFramework Cross-Compilation**: macOS + Xcode Command Line Tools (`iphoneos` and `iphonesimulator` SDKs, deployment target `iOS 14.0+`)
- **Windows `x86_64` Cross-Compilation**: `mingw-w64` POSIX toolchain (`x86_64-w64-mingw32-g++-posix`)

#### Turnkey Platform Build Scripts

```bash
# 1. Linux x86_64 (AVX-512/AVX2 + noexecstack; staged under build/linux-x64/sdk/)
./scripts/build-linux-x64.sh

# 2. Linux arm64 / aarch64 (ARMv8.2 NEON + noexecstack; staged under build/linux-arm64/sdk/)
./scripts/build-linux-arm64.sh

# 3. macOS Apple Silicon arm64 (ARM82 enabled; staged under build/macos-arm64/sdk/)
./scripts/build-macos-arm64.sh

# 4. macOS Intel x86_64 (AVX2/SSE4.1; staged under build/macos-x64/sdk/)
./scripts/build-macos-x64.sh

# 5. Windows x86_64 (PE64 DLL + static .a + CLI .exe; staged under build/windows-x64/sdk/)
./scripts/build-windows-x64.sh

# 6. Android arm64-v8a (API 24+, c++_static, 16 KB page-aligned; staged under build/android-arm64-v8a/sdk/)
ANDROID_NDK=/path/to/android-ndk ./scripts/build-android-arm64-shared.sh

# 7. Android armeabi-v7a (API 21+, 32-bit ARMv7 NEON, c++_static; staged under build/android-armeabi-v7a/sdk/)
ANDROID_NDK=/path/to/android-ndk ./scripts/build-android-armv7-shared.sh

# 8. Android x86_64 (API 24+, c++_static, 16 KB page-aligned; staged under build/android-x86_64/sdk/)
ANDROID_NDK=/path/to/android-ndk ./scripts/build-android-x86_64-shared.sh

# 9. iOS arm64 static device SDK (staged under build/ios-arm64/sdk/)
./scripts/build-ios-arm64.sh

# 10. Apple XCFramework (ios-arm64 + universal ios-arm64_x86_64-simulator; staged under build/ios-xcframework/sdk/)
./scripts/build-ios-xcframework.sh
```

#### Building CLI & Examples Against an Existing Prebuilt SDK

You can compile `voxnexus-sherpa-mnn-cli` and `examples/c-api-minimal` directly against any extracted SDK directory without rebuilding `MNN` (set `-DVOXNEXUS_LINK_STATIC=ON` for static `.a` linking):

```bash
cmake -S . -B build-cli -DVOXNEXUS_SDK_DIR=/path/to/sdk -DVOXNEXUS_LINK_STATIC=OFF && cmake --build build-cli -j4
```

### 5.3 Prebuilt Release Tarballs & SHA-256 Checksums (`v0.1.1`)

| Release Artifact | Size | Target Platform & Contents | SHA-256 Checksum |
| --- | ---: | --- | --- |
| `VoxNexus-sherpa-mnn-v0.1.1-linux-x64.tar.gz` | `8.98 MB` | Linux `x86_64` (glibc 2.35+, `$ORIGIN/../lib` RPATH): `bin/voxnexus-sherpa-mnn-cli` + `.so` + `.a` + `include/` | `e3aaf6ef5b2beffba1500df4e077e98e9d9a2c8c3a64480176a910bc448e8977` |
| `VoxNexus-sherpa-mnn-v0.1.1-linux-arm64.tar.gz` | `8.26 MB` | Linux `arm64` / `aarch64` (glibc 2.35+, `$ORIGIN/../lib` RPATH): `bin/voxnexus-sherpa-mnn-cli` + `.so` + `.a` + `include/` | `978f4879f02622005bc36894e9974ae5d18c48b32ad9f1ad42458dc3473780f6` |
| `VoxNexus-sherpa-mnn-v0.1.1-macos-arm64.tar.gz` | `6.39 MB` | macOS `arm64` Apple Silicon (macOS 11.0+): `bin/voxnexus-sherpa-mnn-cli` + `.dylib` + `.a` + `include/` | `2c8821fda37d040344819e880385f38718e2c4d987e0733368841f4d0c19e4a3` |
| `VoxNexus-sherpa-mnn-v0.1.1-macos-x64.tar.gz` | `7.47 MB` | macOS `x86_64` Intel (macOS 11.0+, AVX2): `bin/voxnexus-sherpa-mnn-cli` + `.dylib` + `.a` + `include/` | `019f1cc25b10f79bfe475ddbd1edd4b24a3bb07610a3227e592a4764ddcfa09f` |
| `VoxNexus-sherpa-mnn-v0.1.1-windows-x64.tar.gz` | `9.58 MB` | Windows `x86_64` (64-bit PE64, zero external runtime DLLs): `bin/voxnexus-sherpa-mnn-cli.exe` + `.dll` + `.dll.a` + `.a` + `include/` | `9c54781634b6c2dce867cd7f780ba1bc7a0375f6b341ac235ba1665ae4a789c4` |
| `VoxNexus-sherpa-mnn-v0.1.1-android-arm64-v8a.tar.gz` | `7.77 MB` | Android `arm64-v8a` (API 24+, 16 KB aligned): `libMNN.so` + `libsherpa-mnn-c-api.so` + `.a` + `include/` + JNI example | `125bb4b3c1d2213192bee5a82746f82489bc3300709b6ab752a311c36f93f7d6` |
| `VoxNexus-sherpa-mnn-v0.1.1-android-armeabi-v7a.tar.gz` | `7.06 MB` | Android `armeabi-v7a` (API 21+, 32-bit NEON): `libMNN.so` + `libsherpa-mnn-c-api.so` + `.a` + `include/` + JNI example | `87430c79df7d412de9a89c3cad5a97c741f8b596bd0bc95500ccfa313989bd51` |
| `VoxNexus-sherpa-mnn-v0.1.1-android-x86_64.tar.gz` | `8.08 MB` | Android `x86_64` Emulator/Chromebook (API 24+, 16 KB aligned): `libMNN.so` + `libsherpa-mnn-c-api.so` + `.a` + `include/` + JNI example | `872ded2e8833bdcbdab2b3e99747418e03fdf2b5f7aa747515a5d77aca99e649` |
| `VoxNexus-sherpa-mnn-v0.1.1-ios-arm64.tar.gz` | `4.39 MB` | iOS `arm64` Device Static SDK (iOS 14.0+, ARMv8.2): `libMNN.a` + `libsherpa-mnn-c-api.a` + frontend/decoder `.a` + `include/` | `d1b7c83b20fa17f1d1eeba0a251f3a8a077e761b91de11d723c5dafbd0b201ce` |
| `VoxNexus-sherpa-mnn-v0.1.1-ios-xcframework.tar.gz` | `13.36 MB` | Apple `VoxNexusSherpaMnn.xcframework` (iOS 14.0+ `ios-arm64` device + universal `ios-arm64_x86_64-simulator` + `Headers/`) | `2a064807a13f457a8018233f232075d8edcf44646a2bca15e23d3e166199005b` |
| `silero_vad.mnn` | `2.21 MB` | `Silero VAD` MNN 3.6.2 voice activity detector graph (MIT, used by `--vad-model` & client apps) | `2e27263da684909d132e75cb6b8a93fd312467c1e0609c7a61468b1fef13155b` |
| `VoxNexus-sherpa-mnn-v0.1.1.cdx.json` | `14.1 KB` | CycloneDX 1.5 Software Bill of Materials (SBOM) | `3a1ba935d73a650bfd2d2be6aee8cc4e00a59e764d19d58f10dde64e101ae85c` |

### 5.4 `voxnexus-sherpa-mnn-cli` Option Reference

| CLI Flag | Default | Description |
| --- | :---: | --- |
| `--mode <streaming\|offline>` | `streaming` | `streaming` feeds chunked real-time frames (`mnn/`); `offline` automatically detects full-context `mnn-offline/` (`SherpaMnnOfflineRecognizer`) or runs one-shot / VAD-segmented transcription on `mnn/` |
| `--model-dir <dir>` | *(Required)* | Directory containing `encoder.mnn`, `decoder.mnn`, `joiner.mnn`, and `tokens.txt` |
| `--wav <file.wav>` | *(Required)* | Input `16 kHz` WAV file (`16-bit PCM` or `32-bit IEEE float`; multi-channel audio is automatically downmixed to mono) |
| `--vad-model <silero_vad.mnn>` | *(None)* | Optional `Silero VAD` MNN model for speech segmentation (`--vad-threshold 0.5`, `--vad-min-silence 0.25`, `--vad-min-speech 0.15`, `--vad-max-speech 20.0`) |
| `--threads <int>` | `2` | Number of CPU worker threads |
| `--chunk-ms <int>` | `60` | Streaming frame chunk duration in milliseconds (`60 ms` = `960` samples at `16 kHz`) |
| `--decoding-method <str>` | `modified_beam_search` | Decoding algorithm: `modified_beam_search` or `greedy_search` |
| `--max-active-paths <int>` | `4` | Beam width for `modified_beam_search` |
| `--blank-penalty <float>` | Auto | Transducer blank penalty; defaults automatically to `0.6` for CJK `tokens.txt` and `0.0` for English BPE |
| `--model-type <str>` | `zipformer2` | Transducer architecture identifier (`zipformer2`, `zipformer`, `conformer`, `transducer`) |
| `--encoder` / `--decoder` / `--joiner` / `--tokens` | *(None)* | Explicit file path overrides for individual transducer components |
| `--offline-recognizer` | Auto | Force standalone `SherpaMnnOfflineRecognizer` in `--mode offline` (auto-enabled for 2-input full-context `encoder.mnn`, `--offline-paraformer`, `--offline-nemo-ctc`, or `--offline-sense-voice`) |
| `--json` | `false` | Emit machine-readable JSON output including transcript, RTF, latencies, and RSS/PSS memory |
| `--debug` | `false` | Enable verbose engine debug logging |

- **Runtime Environment Variable**: `SHERPA_MNN_DYNAMIC_QUANT` (defaults to `1` to enable MNN dynamic activation quantization; set `0` to disable).

### 5.5 C / C++ API & Android JNI Integration

`VoxNexus-sherpa-mnn` preserves the exact C struct layouts and symbol names of `sherpa-mnn/c-api/c-api.h` (complete runnable source in [`examples/c-api-minimal/main.c`](examples/c-api-minimal/main.c)):

```c
#include "sherpa-mnn/c-api/c-api.h"

SherpaMnnOnlineRecognizerConfig cfg;
memset(&cfg, 0, sizeof(cfg));
cfg.feat_config.sample_rate = 16000;
cfg.feat_config.feature_dim = 80;
cfg.model_config.transducer.encoder = "/path/to/model/encoder.mnn";
cfg.model_config.transducer.decoder = "/path/to/model/decoder.mnn";
cfg.model_config.transducer.joiner  = "/path/to/model/joiner.mnn";
cfg.model_config.tokens             = "/path/to/model/tokens.txt";
cfg.model_config.num_threads        = 2;
cfg.model_config.provider           = "cpu";
cfg.model_config.model_type         = "zipformer2";
cfg.decoding_method                 = "modified_beam_search";
cfg.max_active_paths                = 4;
cfg.blank_penalty                   = 0.6f; // Recommended: 0.6f for zh, 0.0f for en

const SherpaMnnOnlineRecognizer *rec = SherpaMnnCreateOnlineRecognizer(&cfg);
const SherpaMnnOnlineStream *stream  = SherpaMnnCreateOnlineStream(rec);

// 1. Streaming mode: feed 60 ms chunks (960 samples @ 16 kHz) in a loop
// 2. Offline mode: feed the entire waveform buffer in a single call
SherpaMnnOnlineStreamAcceptWaveform(stream, 16000, pcm_float_samples, num_samples);
while (SherpaMnnIsOnlineStreamReady(rec, stream)) {
  SherpaMnnDecodeOnlineStream(rec, stream);
}

// Flush right-context lookahead with 1.5 s (24,000 samples) of tail silence
static float tail_padding[24000] = {0};
SherpaMnnOnlineStreamAcceptWaveform(stream, 16000, tail_padding, 24000);
SherpaMnnOnlineStreamInputFinished(stream);
while (SherpaMnnIsOnlineStreamReady(rec, stream)) {
  SherpaMnnDecodeOnlineStream(rec, stream);
}

const SherpaMnnOnlineRecognizerResult *res = SherpaMnnGetOnlineStreamResult(rec, stream);
printf("Transcript: %s\n", res->text);
SherpaMnnDestroyOnlineRecognizerResult(res);
SherpaMnnDestroyOnlineStream(stream);
SherpaMnnDestroyOnlineRecognizer(rec);
```

- **Android JNI Integration ([`examples/android-jni-minimal/`](examples/android-jni-minimal/))**:
  - **Shared `.so` Linking (default `-DVOXNEXUS_ANDROID_USE_STATIC=OFF`)**: Package `libMNN.so` and `libsherpa-mnn-c-api.so` inside `jniLibs/<abi>/` and link your JNI library against them.
  - **Single-Library Static `.a` Linking (`-DVOXNEXUS_ANDROID_USE_STATIC=ON`)**: Statically link `libMNN.a`, `libsherpa-mnn-c-api.a`, and frontend/decoder archives into a single self-contained `libvoxnexus_asr_jni.so` with zero external `.so` dependencies.

### 5.6 Exporting Custom ONNX Models with `MNNConvert`

No proprietary model converter is required. Standard Zipformer2-Transducer and Silero VAD ONNX graphs convert directly with upstream `MNNConvert 3.6.2`:

```bash
MNNConvert -f ONNX --modelFile encoder.onnx --MNNModel encoder.mnn --bizCode biz --weightQuantBits 8
MNNConvert -f ONNX --modelFile decoder.onnx --MNNModel decoder.mnn --bizCode biz --weightQuantBits 8
MNNConvert -f ONNX --modelFile joiner.onnx  --MNNModel joiner.mnn  --bizCode biz --weightQuantBits 8
MNNConvert -f ONNX --modelFile silero_vad.onnx --MNNModel silero_vad.mnn --bizCode biz
```

---

## 6. Governance, Security & License

- **Bug Reports**: Open a reproducible issue via **GitHub Issues**.
- **Security Disclosures**: Report potential security vulnerabilities privately to **`developer@voxnexus.ai`** (please do not disclose unpatched vulnerabilities in public issues).
- **Pull Requests**: External Pull Requests are not merged directly at this stage; releases are published from audited upstream snapshots, and bug reports in GitHub Issues are incorporated into subsequent tagged releases.
- **License**: Distributed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)). Upstream attributions and modification notes are documented in [`NOTICE`](NOTICE), and third-party license texts are collected in [`licenses/mnn-sherpa-third-party.txt`](licenses/mnn-sherpa-third-party.txt).

---

## 7. Citation

If you use **VoxNexus-ASR**, **VoxNexus-sherpa-mnn**, or the companion demos in your research or product evaluation, please cite:

```bibtex
@software{voxnexus_asr_2026,
  title  = {VoxNexus-ASR: Lightweight On-Device Streaming and Offline Speech Recognition Models and MNN Runtime},
  author = {{VoxNexus Team}},
  year   = {2026},
  url    = {https://github.com/VoxNexusAI/VoxNexus-sherpa-mnn},
  note   = {Models: https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1 and https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1; Live Demo: https://huggingface.co/spaces/voxnexusai/voxnexus-asr-demo; Client Demos: https://github.com/VoxNexusAI/VoxNexus-ASR-Demo}
}
```
