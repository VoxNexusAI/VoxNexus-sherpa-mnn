# Changelog

All notable changes to **`VoxNexus-sherpa-mnn`** are documented in this file.

## [v0.1.1] - 2026-12-04

### Added & Optimized
- **Full-Context Non-Streaming `OfflineTransducer` Inference Acceleration**:
  - Eliminated duplicate `ReadFile` + full-graph `Module::load` probing in `OfflineRecognizerImpl::Create` via fast-path `model_type` routing (`transducer`, `conformer`, `zipformer`, `zipformer2`) and header-only FlatBuffer metadata inspection (`MappedFile` + `MNN::Express::Module::extractInfo`).
  - Added utterance-scoped runtime thread-pool activation (`Executor::RuntimeManager::activte()` / `OfflineTransducerModel::Activate`) and single-utterance zero-copy tensor paths in `OfflineRecognizerTransducerImpl::DecodeStreams`, bypassing redundant `PadSequence` and `PackPaddedSequence` buffer copies.
  - Ported `DecoderOutCache` context-suffix caching, fixed-shape `[max_active_paths, dim]` joiner input buffers, and single-pass ARM NEON `RowLogSumExpTopK` / `ArgMaxWithBlankPenalty` search to `OfflineTransducerModifiedBeamSearchDecoder` and `OfflineTransducerGreedySearchDecoder` with 100% lossless transcript equivalence and full C API (`c-api.h`) binary backward compatibility.
- **Smart CLI Model Graph Detection & `--variant <streaming|offline>` Downloader**:
  - `voxnexus-sherpa-mnn-cli` (`v0.1.1`) inspects `encoder.mnn` inputs and metadata via `Module::extractInfo` in microseconds: `--mode offline` automatically routes 2-input full-context encoders (`mnn-offline/`) to `SherpaMnnOfflineRecognizer` without requiring `--offline-recognizer`, and `--mode streaming` emits a clear error message if given a non-streaming 2-input encoder.
  - `scripts/download-hf-model.sh` adds `--variant <streaming|offline>` (and `--offline` / `--streaming` aliases) to download either `mnn/*` (default) or `mnn-offline/*` from official gated Hugging Face model repositories.
  - Updated prebuilt SDK tarballs across all 10 target platforms and CycloneDX 1.5 SBOM (`VoxNexus-sherpa-mnn-v0.1.1.cdx.json`).

## [v0.1.0] - 2026-11-27

### Added
- Initial open-source release of **`VoxNexus-sherpa-mnn`** (Apache-2.0), built on upstream `alibaba/MNN 3.6.2` and `sherpa-mnn` (`v1.10.46` C/C++ API compatible).
- **Zero-Copy Model Loader & Low-Memory Initialization**:
  - `MNN::Express::Module::extractInfo` header-only FlatBuffer metadata reader avoiding duplicate model graph loads during recognizer setup (`58–75%` faster cold model load).
  - POSIX `mmap` (`MappedFile`) and Android `AAsset_getBuffer` read-only model loading plus borrowed FlatBuffer rearrangement buffers (`27–59%` lower peak physical memory).
- **Streaming & Offline Zipformer2-Transducer Inference Optimizations**:
  - Zero-reallocation single-stream encoder state reuse (`batch_size == 1`), eliminating per-chunk state tensor cloning and static buffer churn.
  - Stateless decoder context-suffix embedding cache (`DecoderOutCache`) and ARM NEON vectorized `LogAdd` / top-k beam search (`32–58%` lower RTF across arm64, armv7, and x86_64).
- **Unified `voxnexus-sherpa-mnn-cli`**:
  - Supports both `--mode streaming` (`60 ms` chunks, reporting cold load, first-token latency, decode time, RTF, and RSS/PSS memory) and `--mode offline` (one-shot or `--vad-model silero_vad.mnn` speech-segmented) on a **single shared MNN Streaming Zipformer2-Transducer model directory**, as well as standalone `SherpaMnnOfflineRecognizer` models.
  - Built-in customer registration guidance for official gated Hugging Face models (`voxnexusai/VoxNexus-ASR-zh-28M-v1` and `voxnexusai/VoxNexus-ASR-en-24M-v1`).
- **Turnkey Build Scripts, Examples & Prebuilt SDKs**:
  - `scripts/download-hf-model.sh` with HTTP 401/403 registration guidance.
  - Turnkey build scripts and prebuilt SDK tarballs across 10 targets: `linux-x64`, `linux-arm64`, `macos-arm64`, `macos-x64`, `windows-x64`, `android-arm64-v8a` (16 KB ELF page-aligned), `android-armeabi-v7a`, `android-x86_64` (16 KB ELF page-aligned), `ios-arm64`, and `ios-xcframework` (`VoxNexusSherpaMnn.xcframework`).
  - `examples/c-api-minimal/` and `examples/android-jni-minimal/`.
  - CycloneDX 1.5 SBOM (`VoxNexus-sherpa-mnn-v0.1.0.cdx.json`) and complete third-party license notices (`NOTICE`, `licenses/mnn-sherpa-third-party.txt`).
