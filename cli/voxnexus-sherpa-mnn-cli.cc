// cli/voxnexus-sherpa-mnn-cli.cc
//
// Copyright (c) 2026 VoxNexus
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

#include <MNN/expr/Module.hpp>
#include "sherpa-mnn/c-api/c-api.h"

namespace {

constexpr const char *kVersion = "0.1.1";
constexpr const char *kHfZhUrl = "https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1";
constexpr const char *kHfEnUrl = "https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1";

struct CliOptions {
  std::string mode = "streaming";  // streaming | offline
  std::string model_dir;
  std::string encoder;
  std::string decoder;
  std::string joiner;
  std::string tokens;
  std::string vad_model;
  std::string wav_path;
  std::string model_type = "zipformer2";
  bool has_explicit_model_type = false;
  std::string decoding_method = "modified_beam_search";
  std::string provider = "cpu";

  // Optional true-offline recognizer model paths (SherpaMnnOfflineRecognizer)
  bool use_offline_recognizer = false;
  std::string offline_paraformer;
  std::string offline_nemo_ctc;
  std::string offline_sense_voice;
  std::string sense_voice_lang = "auto";
  bool sense_voice_itn = true;

  int32_t num_threads = 2;
  int32_t max_active_paths = 4;
  int32_t chunk_ms = 60;
  float blank_penalty = 0.0f;
  bool has_explicit_blank_penalty = false;
  float vad_threshold = 0.5f;
  float vad_min_silence = 0.25f;
  float vad_min_speech = 0.15f;
  float vad_max_speech = 20.0f;
  bool json_output = false;
  bool debug = false;
};

struct MemoryMetrics {
  double peak_rss_mb = 0.0;
  double pss_mb = 0.0;
  bool has_pss = false;
};

MemoryMetrics QueryProcessMemory() {
  MemoryMetrics m;
#if defined(__linux__)
  // Read VmHWM from /proc/self/status for Peak RSS
  {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
      if (line.rfind("VmHWM:", 0) == 0) {
        long kb = 0;
        if (std::sscanf(line.c_str(), "VmHWM: %ld", &kb) == 1) {
          m.peak_rss_mb = static_cast<double>(kb) / 1024.0;
        }
        break;
      }
    }
  }
  // Read Pss from /proc/self/smaps_rollup if available
  {
    std::ifstream smaps("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(smaps, line)) {
      if (line.rfind("Pss:", 0) == 0) {
        long kb = 0;
        if (std::sscanf(line.c_str(), "Pss: %ld", &kb) == 1 && kb > 0) {
          m.pss_mb = static_cast<double>(kb) / 1024.0;
          m.has_pss = true;
        }
        break;
      }
    }
  }
  if (m.peak_rss_mb <= 0.0) {
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
      m.peak_rss_mb = static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
  }
#elif defined(__APPLE__)
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    // On Darwin ru_maxrss is in bytes
    m.peak_rss_mb = static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
  }
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
    m.pss_mb = static_cast<double>(vm_info.phys_footprint) / (1024.0 * 1024.0);
    m.has_pss = true;
  }
#endif
  return m;
}

bool FileExists(const std::string &path) {
  if (path.empty()) return false;
  std::ifstream f(path, std::ios::binary);
  return f.good();
}

struct EncoderGraphProbe {
  bool ok = false;
  size_t num_inputs = 0;
  size_t num_outputs = 0;
  std::string model_type;
  bool has_decode_chunk_len = false;

  bool IsFullContextOfflineTransducer() const {
    return ok && !has_decode_chunk_len &&
           (num_inputs == 2 || (num_inputs == 0 && num_outputs == 2));
  }

  bool IsStreamingStatefulTransducer() const {
    return ok && (num_inputs > 2 || num_outputs > 2 || has_decode_chunk_len);
  }
};

EncoderGraphProbe ProbeEncoderMnn(const std::string &path) {
  EncoderGraphProbe res;
  if (path.empty()) return res;

  MNN::Express::Module::Info info;
  bool extracted = false;

#if defined(_WIN32)
  HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                             nullptr);
  if (hFile != INVALID_HANDLE_VALUE) {
    LARGE_INTEGER fsz{};
    if (GetFileSizeEx(hFile, &fsz) && fsz.QuadPart > 8) {
      HANDLE hMap =
          CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
      if (hMap != nullptr) {
        const void *view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (view != nullptr) {
          extracted = MNN::Express::Module::extractInfo(
              static_cast<const uint8_t *>(view),
              static_cast<size_t>(fsz.QuadPart), &info);
          UnmapViewOfFile(view);
        }
        CloseHandle(hMap);
      }
    }
    CloseHandle(hFile);
  }
#else
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    struct stat st {};
    if (::fstat(fd, &st) == 0 && st.st_size > 8) {
      const size_t len = static_cast<size_t>(st.st_size);
      void *addr = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
      if (addr != MAP_FAILED) {
        extracted = MNN::Express::Module::extractInfo(
            static_cast<const uint8_t *>(addr), len, &info);
        ::munmap(addr, len);
      }
    }
    ::close(fd);
  }
#endif

  if (!extracted) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (f.good()) {
      const std::streamsize sz = f.tellg();
      if (sz > 8) {
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        if (f.read(reinterpret_cast<char *>(buf.data()), sz)) {
          extracted = MNN::Express::Module::extractInfo(buf.data(), buf.size(),
                                                        &info);
        }
      }
    }
  }

  if (!extracted) return res;
  res.ok = true;
  res.num_inputs = info.inputNames.size();
  res.num_outputs = info.outputNames.size();
  auto it_type = info.metaData.find("model_type");
  if (it_type != info.metaData.end()) {
    res.model_type = it_type->second;
  }
  res.has_decode_chunk_len =
      (info.metaData.find("decode_chunk_len") != info.metaData.end());
  return res;
}

float InferDefaultBlankPenalty(const std::string &tokens_path) {
  std::ifstream f(tokens_path, std::ios::binary);
  if (!f.good()) return 0.0f;
  std::vector<uint8_t> buf(8192);
  int cjk_count = 0;
  while (f.good()) {
    f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const size_t n = static_cast<size_t>(f.gcount());
    if (n == 0) break;
    for (size_t i = 0; i + 2 < n; ++i) {
      if (buf[i] >= 0xE4 && buf[i] <= 0xE9 &&
          (buf[i + 1] & 0xC0) == 0x80 &&
          (buf[i + 2] & 0xC0) == 0x80) {
        if (++cjk_count >= 16) return 0.6f;
        i += 2;
      }
    }
  }
  return 0.0f;
}

void PrintRegistrationGateGuide(FILE *out) {
  std::fprintf(
      out,
      "\n"
      "================================================================================\n"
      "  Model Weights Required (Gated Customer Registration on Hugging Face)\n"
      "================================================================================\n"
      "  VoxNexus-sherpa-mnn ships zero model weights inside the engine repository or\n"
      "  SDK release tarballs. Official quantized MNN models are hosted on Hugging Face:\n"
      "\n"
      "    - Chinese (Mandarin): %s\n"
      "    - English:            %s\n"
      "\n"
      "  How to obtain model weights:\n"
      "    1. Visit the Hugging Face model page above and complete the customer\n"
      "       registration form to unlock gated repository access.\n"
      "    2. Generate a Hugging Face User Access Token (Read permission) at:\n"
      "       https://huggingface.co/settings/tokens\n"
      "    3. Download the model directory using the helper script:\n"
      "       ./scripts/download-hf-model.sh zh --token <HF_TOKEN> --out-dir ./models/zh\n"
      "       ./scripts/download-hf-model.sh en --token <HF_TOKEN> --out-dir ./models/en\n"
      "       ./scripts/download-hf-model.sh zh --variant offline --token <HF_TOKEN> --out-dir ./models/zh-offline\n"
      "================================================================================\n\n",
      kHfZhUrl, kHfEnUrl);
}

void PrintUsage(const char *prog, FILE *out) {
  std::fprintf(
      out,
      "voxnexus-sherpa-mnn-cli v%s (Apache-2.0)\n"
      "Lightweight streaming & offline speech recognition CLI powered by VoxNexus-sherpa-mnn.\n\n"
      "Usage:\n"
      "  %s --model-dir <dir> --wav <audio_16k.wav> [--mode streaming|offline] [options]\n\n"
      "Core Options:\n"
      "  --mode <streaming|offline>   Inference mode (default: streaming).\n"
      "                               Supports both shared streaming Zipformer2-Transducer\n"
      "                               directories (mnn/) and auto-detected full-context\n"
      "                               offline transducer directories (mnn-offline/).\n"
      "  --model-dir <dir>            Directory containing encoder.mnn, decoder.mnn,\n"
      "                               joiner.mnn, and tokens.txt.\n"
      "  --wav <file.wav>             Input 16 kHz mono 16-bit PCM WAV file.\n"
      "  --vad-model <silero_vad.mnn> Optional Silero VAD MNN model for speech segmentation.\n"
      "  --threads <int>              CPU worker threads (default: 2).\n"
      "  --chunk-ms <int>             Streaming chunk size in milliseconds (default: 60).\n"
      "  --decoding-method <str>      modified_beam_search (default) or greedy_search.\n"
      "  --max-active-paths <int>     Beam size for modified_beam_search (default: 4).\n"
      "  --blank-penalty <float>      Transducer blank penalty (default: auto 0.6 zh / 0.0 en).\n"
      "  --model-type <str>           Online transducer model_type (default: zipformer2).\n\n"
      "Explicit File Overrides & Standalone Offline Recognizer Options:\n"
      "  --encoder <file.mnn>         Explicit encoder.mnn path.\n"
      "  --decoder <file.mnn>         Explicit decoder.mnn path.\n"
      "  --joiner <file.mnn>          Explicit joiner.mnn path.\n"
      "  --tokens <tokens.txt>        Explicit tokens.txt path.\n"
      "  --offline-recognizer         Use SherpaMnnOfflineRecognizer instead of one-shot\n"
      "                               streaming transducer in --mode offline.\n"
      "  --offline-paraformer <f.mnn> Offline Paraformer model.mnn path.\n"
      "  --offline-nemo-ctc <f.mnn>   Offline NeMo CTC model.mnn path.\n"
      "  --offline-sense-voice <f>    Offline SenseVoice model.mnn path.\n"
      "  --json                       Emit machine-readable JSON summary to stdout.\n"
      "  --debug                      Enable engine debug logging.\n"
      "  -h, --help                   Show this help message and model registration guide.\n",
      kVersion, prog);
  PrintRegistrationGateGuide(out);
}

struct AudioBuffer {
  std::vector<float> samples;
  int32_t sample_rate = 16000;
};

// Robust RIFF/WAVE reader supporting extra metadata chunks (LIST/JUNK/fact),
// 16-bit PCM & 32-bit IEEE float, mono or multi-channel downmix, plus C API fallback.
bool LoadWaveFile(const std::string &path, AudioBuffer *out) {
  std::ifstream f(path, std::ios::binary);
  if (!f.good()) return false;

  char riff[12];
  if (!f.read(riff, 12)) return false;
  if (std::memcmp(riff, "RIFF", 4) == 0 && std::memcmp(riff + 8, "WAVE", 4) == 0) {
    uint16_t audio_format = 1;
    uint16_t num_channels = 1;
    uint32_t sample_rate = 16000;
    uint16_t bits_per_sample = 16;
    bool got_fmt = false;

    while (f.good()) {
      char chunk_id[4];
      uint32_t chunk_sz = 0;
      if (!f.read(chunk_id, 4)) break;
      if (!f.read(reinterpret_cast<char *>(&chunk_sz), 4)) break;

      if (std::memcmp(chunk_id, "fmt ", 4) == 0 && chunk_sz >= 16) {
        std::vector<uint8_t> fmt_buf(chunk_sz);
        if (!f.read(reinterpret_cast<char *>(fmt_buf.data()), chunk_sz)) return false;
        std::memcpy(&audio_format, fmt_buf.data() + 0, 2);
        std::memcpy(&num_channels, fmt_buf.data() + 2, 2);
        std::memcpy(&sample_rate, fmt_buf.data() + 4, 4);
        std::memcpy(&bits_per_sample, fmt_buf.data() + 14, 2);
        got_fmt = true;
        if (chunk_sz & 1) f.seekg(1, std::ios::cur);
      } else if (std::memcmp(chunk_id, "data", 4) == 0 && got_fmt) {
        std::vector<uint8_t> raw(chunk_sz);
        f.read(reinterpret_cast<char *>(raw.data()), chunk_sz);
        size_t bytes_read = static_cast<size_t>(f.gcount());
        if (num_channels == 0) return false;

        if (audio_format == 1 && bits_per_sample == 16) {
          size_t frames = bytes_read / (2 * num_channels);
          out->samples.resize(frames);
          const int16_t *pcm = reinterpret_cast<const int16_t *>(raw.data());
          for (size_t i = 0; i < frames; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < num_channels; ++c) {
              acc += static_cast<float>(pcm[i * num_channels + c]) / 32768.0f;
            }
            out->samples[i] = acc / static_cast<float>(num_channels);
          }
          out->sample_rate = static_cast<int32_t>(sample_rate);
          return true;
        } else if (audio_format == 3 && bits_per_sample == 32) {
          size_t frames = bytes_read / (4 * num_channels);
          out->samples.resize(frames);
          const float *flt = reinterpret_cast<const float *>(raw.data());
          for (size_t i = 0; i < frames; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < num_channels; ++c) {
              acc += flt[i * num_channels + c];
            }
            out->samples[i] = acc / static_cast<float>(num_channels);
          }
          out->sample_rate = static_cast<int32_t>(sample_rate);
          return true;
        }
        break;
      } else {
        f.seekg(chunk_sz + (chunk_sz & 1), std::ios::cur);
      }
    }
  }

  const SherpaMnnWave *w = SherpaMnnReadWave(path.c_str());
  if (!w) return false;
  out->sample_rate = w->sample_rate;
  out->samples.assign(w->samples, w->samples + w->num_samples);
  SherpaMnnFreeWave(w);
  return true;
}

std::string Trim(const std::string &s) {
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  size_t e = s.size();
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
  return s.substr(b, e - b);
}

std::string JsonEscape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

struct VadSegmentData {
  int32_t start_sample = 0;
  std::vector<float> samples;
};

bool RunSileroVad(const CliOptions &opts, const AudioBuffer &audio,
                  double *vad_load_ms, std::vector<VadSegmentData> *segments) {
  auto t0 = std::chrono::steady_clock::now();
  SherpaMnnVadModelConfig vcfg;
  std::memset(&vcfg, 0, sizeof(vcfg));
  vcfg.silero_vad.model = opts.vad_model.c_str();
  vcfg.silero_vad.threshold = opts.vad_threshold;
  vcfg.silero_vad.min_silence_duration = opts.vad_min_silence;
  vcfg.silero_vad.min_speech_duration = opts.vad_min_speech;
  vcfg.silero_vad.max_speech_duration = opts.vad_max_speech;
  vcfg.silero_vad.window_size = 512;
  vcfg.sample_rate = 16000;
  vcfg.num_threads = 1;
  vcfg.provider = opts.provider.c_str();
  vcfg.debug = opts.debug ? 1 : 0;

  const SherpaMnnVoiceActivityDetector *vad =
      SherpaMnnCreateVoiceActivityDetector(&vcfg, 60.0f);
  auto t1 = std::chrono::steady_clock::now();
  *vad_load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (!vad) {
    std::fprintf(stderr, "ERROR: Failed to initialize Silero VAD from %s\n",
                 opts.vad_model.c_str());
    return false;
  }

  const int32_t win = 512;
  const int32_t total = static_cast<int32_t>(audio.samples.size());
  struct RawRange {
    int32_t beg;
    int32_t end;
  };
  std::vector<RawRange> ranges;
  auto collect_vad = [&]() {
    while (!SherpaMnnVoiceActivityDetectorEmpty(vad)) {
      const SherpaMnnSpeechSegment *seg = SherpaMnnVoiceActivityDetectorFront(vad);
      // Include 240ms pre-roll and 160ms post-roll from source buffer so onset
      // consonants/syllables before min_speech_duration trigger are preserved.
      int32_t beg = seg->start - 3840;
      if (beg < 0) beg = 0;
      int32_t end = seg->start + seg->n + 2560;
      if (end > total) end = total;
      if (!ranges.empty() && beg <= ranges.back().end) {
        if (end > ranges.back().end) ranges.back().end = end;
      } else if (end > beg) {
        ranges.push_back({beg, end});
      }
      SherpaMnnDestroySpeechSegment(seg);
      SherpaMnnVoiceActivityDetectorPop(vad);
    }
  };
  for (int32_t pos = 0; pos < total; pos += win) {
    int32_t cur = (pos + win <= total) ? win : (total - pos);
    SherpaMnnVoiceActivityDetectorAcceptWaveform(vad, audio.samples.data() + pos, cur);
    collect_vad();
  }
  SherpaMnnVoiceActivityDetectorFlush(vad);
  collect_vad();
  for (const auto &rg : ranges) {
    VadSegmentData d;
    d.start_sample = rg.beg;
    d.samples.assign(audio.samples.begin() + rg.beg, audio.samples.begin() + rg.end);
    segments->push_back(std::move(d));
  }
  SherpaMnnDestroyVoiceActivityDetector(vad);
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  CliOptions opts;
  if (argc <= 1) {
    PrintUsage(argv[0], stderr);
    return 1;
  }

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto need_val = [&](const char *flag) -> const char * {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "ERROR: Missing value for %s\n", flag);
        std::exit(1);
      }
      return argv[++i];
    };

    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0], stdout);
      return 0;
    } else if (arg == "--version") {
      std::printf("voxnexus-sherpa-mnn-cli %s\n", kVersion);
      return 0;
    } else if (arg == "--mode") {
      opts.mode = need_val("--mode");
    } else if (arg == "--model-dir") {
      opts.model_dir = need_val("--model-dir");
    } else if (arg == "--encoder") {
      opts.encoder = need_val("--encoder");
    } else if (arg == "--decoder") {
      opts.decoder = need_val("--decoder");
    } else if (arg == "--joiner") {
      opts.joiner = need_val("--joiner");
    } else if (arg == "--tokens") {
      opts.tokens = need_val("--tokens");
    } else if (arg == "--vad-model") {
      opts.vad_model = need_val("--vad-model");
    } else if (arg == "--wav") {
      opts.wav_path = need_val("--wav");
    } else if (arg == "--threads" || arg == "--num-threads") {
      opts.num_threads = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--chunk-ms") {
      opts.chunk_ms = std::atoi(need_val("--chunk-ms"));
    } else if (arg == "--decoding-method") {
      opts.decoding_method = need_val("--decoding-method");
    } else if (arg == "--max-active-paths") {
      opts.max_active_paths = std::atoi(need_val("--max-active-paths"));
    } else if (arg == "--blank-penalty") {
      opts.blank_penalty = std::strtof(need_val("--blank-penalty"), nullptr);
      opts.has_explicit_blank_penalty = true;
    } else if (arg == "--model-type") {
      opts.model_type = need_val("--model-type");
      opts.has_explicit_model_type = true;
    } else if (arg == "--provider") {
      opts.provider = need_val("--provider");
    } else if (arg == "--offline-recognizer" || arg == "--use-offline-recognizer") {
      opts.use_offline_recognizer = true;
    } else if (arg == "--offline-paraformer") {
      opts.offline_paraformer = need_val("--offline-paraformer");
      opts.use_offline_recognizer = true;
    } else if (arg == "--offline-nemo-ctc") {
      opts.offline_nemo_ctc = need_val("--offline-nemo-ctc");
      opts.use_offline_recognizer = true;
    } else if (arg == "--offline-sense-voice") {
      opts.offline_sense_voice = need_val("--offline-sense-voice");
      opts.use_offline_recognizer = true;
    } else if (arg == "--sense-voice-lang") {
      opts.sense_voice_lang = need_val("--sense-voice-lang");
    } else if (arg == "--vad-threshold") {
      opts.vad_threshold = std::strtof(need_val("--vad-threshold"), nullptr);
    } else if (arg == "--json") {
      opts.json_output = true;
    } else if (arg == "--debug") {
      opts.debug = true;
    } else if (opts.wav_path.empty() && !arg.empty() && arg[0] != '-') {
      opts.wav_path = arg;
    } else {
      std::fprintf(stderr, "ERROR: Unknown option '%s'\n", arg.c_str());
      PrintUsage(argv[0], stderr);
      return 1;
    }
  }

  if (opts.mode != "streaming" && opts.mode != "offline") {
    std::fprintf(stderr, "ERROR: --mode must be 'streaming' or 'offline' (got '%s')\n",
                 opts.mode.c_str());
    return 1;
  }

  if (!opts.model_dir.empty()) {
    if (opts.encoder.empty()) opts.encoder = opts.model_dir + "/encoder.mnn";
    if (opts.decoder.empty()) opts.decoder = opts.model_dir + "/decoder.mnn";
    if (opts.joiner.empty()) opts.joiner = opts.model_dir + "/joiner.mnn";
    if (opts.tokens.empty()) opts.tokens = opts.model_dir + "/tokens.txt";
  }

  const bool has_standalone_offline_model =
      !opts.offline_paraformer.empty() || !opts.offline_nemo_ctc.empty() ||
      !opts.offline_sense_voice.empty();

  // Check model existence and print Customer Registration Gate Guidance if missing
  if (!has_standalone_offline_model) {
    if (opts.encoder.empty() || opts.decoder.empty() || opts.joiner.empty() ||
        opts.tokens.empty()) {
      std::fprintf(stderr,
                   "ERROR: Missing model configuration (--model-dir or --encoder/--decoder/--joiner/--tokens).\n");
      PrintRegistrationGateGuide(stderr);
      return 2;
    }
    std::vector<std::pair<const char *, std::string>> required = {
        {"encoder", opts.encoder},
        {"decoder", opts.decoder},
        {"joiner", opts.joiner},
        {"tokens", opts.tokens},
    };
    bool missing_any = false;
    for (const auto &kv : required) {
      if (!FileExists(kv.second)) {
        std::fprintf(stderr, "ERROR: Required %s file not found: %s\n", kv.first,
                     kv.second.c_str());
        missing_any = true;
      }
    }
    if (missing_any) {
      PrintRegistrationGateGuide(stderr);
      return 2;
    }
  } else {
    if (opts.tokens.empty() || !FileExists(opts.tokens)) {
      std::fprintf(stderr, "ERROR: Required tokens file not found: %s\n",
                   opts.tokens.c_str());
      PrintRegistrationGateGuide(stderr);
      return 2;
    }
    if (!opts.offline_paraformer.empty() && !FileExists(opts.offline_paraformer)) {
      std::fprintf(stderr, "ERROR: Offline Paraformer model not found: %s\n",
                   opts.offline_paraformer.c_str());
      PrintRegistrationGateGuide(stderr);
      return 2;
    }
    if (!opts.offline_nemo_ctc.empty() && !FileExists(opts.offline_nemo_ctc)) {
      std::fprintf(stderr, "ERROR: Offline NeMo CTC model not found: %s\n",
                   opts.offline_nemo_ctc.c_str());
      PrintRegistrationGateGuide(stderr);
      return 2;
    }
    if (!opts.offline_sense_voice.empty() && !FileExists(opts.offline_sense_voice)) {
      std::fprintf(stderr, "ERROR: Offline SenseVoice model not found: %s\n",
                   opts.offline_sense_voice.c_str());
      PrintRegistrationGateGuide(stderr);
      return 2;
    }
  }

  if (!opts.vad_model.empty() && !FileExists(opts.vad_model)) {
    std::fprintf(stderr, "ERROR: Silero VAD model file not found: %s\n",
                 opts.vad_model.c_str());
    return 2;
  }

  if (opts.wav_path.empty() || !FileExists(opts.wav_path)) {
    std::fprintf(stderr, "ERROR: Input WAV file missing or not found: %s\n",
                 opts.wav_path.empty() ? "<unset>" : opts.wav_path.c_str());
    return 3;
  }

  EncoderGraphProbe enc_probe;
  if (!has_standalone_offline_model) {
    enc_probe = ProbeEncoderMnn(opts.encoder);
    if (enc_probe.IsFullContextOfflineTransducer()) {
      if (opts.mode == "streaming") {
        std::fprintf(
            stderr,
            "ERROR: Non-streaming full-context encoder detected (%s; %zu inputs [x, x_lens]).\n"
            "  '--mode streaming' requires a streaming stateful encoder with cache inputs ('mnn/').\n"
            "  To run full-context offline inference with this model, pass:\n"
            "    --mode offline\n"
            "  Or download the streaming model variant via:\n"
            "    ./scripts/download-hf-model.sh <zh|en> --variant streaming --token <HF_TOKEN>\n",
            opts.encoder.c_str(),
            enc_probe.num_inputs > 0 ? enc_probe.num_inputs : enc_probe.num_outputs);
        return 2;
      }
      opts.use_offline_recognizer = true;
    } else if (enc_probe.IsStreamingStatefulTransducer() &&
               opts.mode == "offline" && opts.use_offline_recognizer) {
      std::fprintf(
          stderr,
          "ERROR: Streaming stateful encoder detected (%s; %zu inputs).\n"
          "  Omit '--offline-recognizer' to run '--mode offline' on a streaming Zipformer2-Transducer\n"
          "  directory, or download the full-context offline variant via '--variant offline'.\n",
          opts.encoder.c_str(), enc_probe.num_inputs);
      return 2;
    }
  }

  AudioBuffer audio;
  if (!LoadWaveFile(opts.wav_path, &audio) || audio.samples.empty()) {
    std::fprintf(stderr, "ERROR: Failed to parse WAV audio file: %s\n",
                 opts.wav_path.c_str());
    return 3;
  }

  // Resample to 16 kHz if input WAV uses a different sample rate
  if (audio.sample_rate != 16000) {
    const SherpaMnnLinearResampler *resampler =
        SherpaMnnCreateLinearResampler(audio.sample_rate, 16000, 7950.0f, 6);
    if (!resampler) {
      std::fprintf(stderr, "ERROR: Failed to create resampler (%d -> 16000 Hz)\n",
                   audio.sample_rate);
      return 3;
    }
    const SherpaMnnResampleOut *resampled = SherpaMnnLinearResamplerResample(
        resampler, audio.samples.data(), static_cast<int32_t>(audio.samples.size()), 1);
    audio.samples.assign(resampled->samples, resampled->samples + resampled->n);
    audio.sample_rate = 16000;
    SherpaMnnLinearResamplerResampleFree(resampled);
    SherpaMnnDestroyLinearResampler(resampler);
  }

  if (!opts.has_explicit_blank_penalty && !opts.tokens.empty()) {
    opts.blank_penalty = InferDefaultBlankPenalty(opts.tokens);
  }

  const double audio_dur_s = static_cast<double>(audio.samples.size()) / 16000.0;
  double vad_load_ms = 0.0;
  std::vector<VadSegmentData> vad_segments;
  if (!opts.vad_model.empty()) {
    if (!RunSileroVad(opts, audio, &vad_load_ms, &vad_segments)) {
      return 4;
    }
  }

  double cold_load_ms = 0.0;
  double first_token_ms = -1.0;
  double first_token_audio_s = -1.0;
  double total_decode_ms = 0.0;
  std::string transcript;

  if (opts.mode == "offline" && opts.use_offline_recognizer) {
    // True SherpaMnnOfflineRecognizer path
    SherpaMnnOfflineRecognizerConfig ocfg;
    std::memset(&ocfg, 0, sizeof(ocfg));
    ocfg.feat_config.sample_rate = 16000;
    ocfg.feat_config.feature_dim = 80;
    std::string offline_model_type;
    if (!opts.offline_paraformer.empty()) {
      ocfg.model_config.paraformer.model = opts.offline_paraformer.c_str();
    } else if (!opts.offline_nemo_ctc.empty()) {
      ocfg.model_config.nemo_ctc.model = opts.offline_nemo_ctc.c_str();
    } else if (!opts.offline_sense_voice.empty()) {
      ocfg.model_config.sense_voice.model = opts.offline_sense_voice.c_str();
      ocfg.model_config.sense_voice.language = opts.sense_voice_lang.c_str();
      ocfg.model_config.sense_voice.use_itn = opts.sense_voice_itn ? 1 : 0;
    } else {
      ocfg.model_config.transducer.encoder = opts.encoder.c_str();
      ocfg.model_config.transducer.decoder = opts.decoder.c_str();
      ocfg.model_config.transducer.joiner = opts.joiner.c_str();
      offline_model_type =
          opts.has_explicit_model_type
              ? opts.model_type
              : (!enc_probe.model_type.empty() ? enc_probe.model_type
                                               : std::string("transducer"));
      ocfg.model_config.model_type = offline_model_type.c_str();
    }
    ocfg.model_config.tokens = opts.tokens.c_str();
    ocfg.model_config.num_threads = opts.num_threads;
    ocfg.model_config.provider = opts.provider.c_str();
    ocfg.model_config.debug = opts.debug ? 1 : 0;
    ocfg.decoding_method = opts.decoding_method.c_str();
    ocfg.max_active_paths = opts.max_active_paths;
    ocfg.blank_penalty = opts.blank_penalty;

    auto t_load0 = std::chrono::steady_clock::now();
    const SherpaMnnOfflineRecognizer *rec = SherpaMnnCreateOfflineRecognizer(&ocfg);
    auto t_load1 = std::chrono::steady_clock::now();
    cold_load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    if (!rec) {
      std::fprintf(stderr, "ERROR: SherpaMnnCreateOfflineRecognizer failed.\n");
      return 5;
    }

    auto t_dec0 = std::chrono::steady_clock::now();
    if (!opts.vad_model.empty()) {
      std::ostringstream oss;
      for (size_t i = 0; i < vad_segments.size(); ++i) {
        const SherpaMnnOfflineStream *s = SherpaMnnCreateOfflineStream(rec);
        SherpaMnnAcceptWaveformOffline(
            s, 16000, vad_segments[i].samples.data(),
            static_cast<int32_t>(vad_segments[i].samples.size()));
        SherpaMnnDecodeOfflineStream(rec, s);
        const SherpaMnnOfflineRecognizerResult *r = SherpaMnnGetOfflineStreamResult(s);
        std::string seg_txt = Trim(r && r->text ? r->text : "");
        if (!seg_txt.empty()) {
          if (oss.tellp() > 0) oss << " ";
          oss << seg_txt;
        }
        SherpaMnnDestroyOfflineRecognizerResult(r);
        SherpaMnnDestroyOfflineStream(s);
      }
      transcript = oss.str();
    } else {
      const SherpaMnnOfflineStream *s = SherpaMnnCreateOfflineStream(rec);
      SherpaMnnAcceptWaveformOffline(
          s, 16000, audio.samples.data(), static_cast<int32_t>(audio.samples.size()));
      SherpaMnnDecodeOfflineStream(rec, s);
      const SherpaMnnOfflineRecognizerResult *r = SherpaMnnGetOfflineStreamResult(s);
      transcript = Trim(r && r->text ? r->text : "");
      SherpaMnnDestroyOfflineRecognizerResult(r);
      SherpaMnnDestroyOfflineStream(s);
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    total_decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    SherpaMnnDestroyOfflineRecognizer(rec);
  } else {
    // Unified MNN Streaming Zipformer2-Transducer path supporting BOTH
    // --mode streaming (chunked) and --mode offline (one-shot / VAD-segmented)!
    SherpaMnnOnlineRecognizerConfig cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.feat_config.sample_rate = 16000;
    cfg.feat_config.feature_dim = 80;
    cfg.model_config.transducer.encoder = opts.encoder.c_str();
    cfg.model_config.transducer.decoder = opts.decoder.c_str();
    cfg.model_config.transducer.joiner = opts.joiner.c_str();
    cfg.model_config.tokens = opts.tokens.c_str();
    cfg.model_config.num_threads = opts.num_threads;
    cfg.model_config.provider = opts.provider.c_str();
    cfg.model_config.debug = opts.debug ? 1 : 0;
    cfg.model_config.model_type = opts.model_type.c_str();
    cfg.decoding_method = opts.decoding_method.c_str();
    cfg.max_active_paths = opts.max_active_paths;
    cfg.blank_penalty = opts.blank_penalty;

    auto t_load0 = std::chrono::steady_clock::now();
    const SherpaMnnOnlineRecognizer *rec = SherpaMnnCreateOnlineRecognizer(&cfg);
    auto t_load1 = std::chrono::steady_clock::now();
    cold_load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    if (!rec) {
      std::fprintf(stderr, "ERROR: SherpaMnnCreateOnlineRecognizer failed.\n");
      return 5;
    }

    std::vector<float> tail_padding(24000, 0.0f);  // 1.5s tail padding matching official C48 model card

    if (opts.mode == "streaming") {
      const int32_t chunk_samples =
          (opts.chunk_ms > 0 ? opts.chunk_ms : 60) * 16;  // 16 samples/ms at 16 kHz

      auto decode_chunked_buffer = [&](const float *buf, int32_t n_samples,
                                       double base_audio_s) -> std::string {
        const SherpaMnnOnlineStream *s = SherpaMnnCreateOnlineStream(rec);
        for (int32_t pos = 0; pos < n_samples; pos += chunk_samples) {
          int32_t cur = (pos + chunk_samples <= n_samples) ? chunk_samples
                                                           : (n_samples - pos);
          auto tc0 = std::chrono::steady_clock::now();
          SherpaMnnOnlineStreamAcceptWaveform(s, 16000, buf + pos, cur);
          while (SherpaMnnIsOnlineStreamReady(rec, s)) {
            SherpaMnnDecodeOnlineStream(rec, s);
          }
          if (first_token_ms < 0.0) {
            const SherpaMnnOnlineRecognizerResult *partial =
                SherpaMnnGetOnlineStreamResult(rec, s);
            if (partial && partial->text && !Trim(partial->text).empty()) {
              auto tc1 = std::chrono::steady_clock::now();
              double step_ms =
                  std::chrono::duration<double, std::milli>(tc1 - tc0).count();
              first_token_ms = total_decode_ms + step_ms;
              first_token_audio_s =
                  base_audio_s + static_cast<double>(pos + cur) / 16000.0;
            }
            if (partial) SherpaMnnDestroyOnlineRecognizerResult(partial);
          }
          auto tc1 = std::chrono::steady_clock::now();
          total_decode_ms +=
              std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        }
        auto tf0 = std::chrono::steady_clock::now();
        SherpaMnnOnlineStreamAcceptWaveform(
            s, 16000, tail_padding.data(), static_cast<int32_t>(tail_padding.size()));
        SherpaMnnOnlineStreamInputFinished(s);
        while (SherpaMnnIsOnlineStreamReady(rec, s)) {
          SherpaMnnDecodeOnlineStream(rec, s);
        }
        const SherpaMnnOnlineRecognizerResult *final_res =
            SherpaMnnGetOnlineStreamResult(rec, s);
        std::string txt = Trim(final_res && final_res->text ? final_res->text : "");
        auto tf1 = std::chrono::steady_clock::now();
        double flush_ms = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
        if (first_token_ms < 0.0 && !txt.empty()) {
          first_token_ms = total_decode_ms + flush_ms;
          first_token_audio_s =
              base_audio_s + static_cast<double>(n_samples) / 16000.0;
        }
        total_decode_ms += flush_ms;
        if (final_res) SherpaMnnDestroyOnlineRecognizerResult(final_res);
        SherpaMnnDestroyOnlineStream(s);
        return txt;
      };

      if (!opts.vad_model.empty()) {
        std::ostringstream oss;
        for (size_t i = 0; i < vad_segments.size(); ++i) {
          std::string seg_txt = decode_chunked_buffer(
              vad_segments[i].samples.data(),
              static_cast<int32_t>(vad_segments[i].samples.size()),
              static_cast<double>(vad_segments[i].start_sample) / 16000.0);
          if (!seg_txt.empty()) {
            if (oss.tellp() > 0) oss << " ";
            oss << seg_txt;
          }
        }
        transcript = oss.str();
      } else {
        transcript = decode_chunked_buffer(
            audio.samples.data(), static_cast<int32_t>(audio.samples.size()), 0.0);
      }
    } else {
      // --mode offline using the single shared Streaming Zipformer2-Transducer model!
      auto t_dec0 = std::chrono::steady_clock::now();
      auto decode_oneshot = [&](const float *buf, int32_t n_samples) -> std::string {
        const SherpaMnnOnlineStream *s = SherpaMnnCreateOnlineStream(rec);
        SherpaMnnOnlineStreamAcceptWaveform(s, 16000, buf, n_samples);
        SherpaMnnOnlineStreamAcceptWaveform(
            s, 16000, tail_padding.data(), static_cast<int32_t>(tail_padding.size()));
        SherpaMnnOnlineStreamInputFinished(s);
        while (SherpaMnnIsOnlineStreamReady(rec, s)) {
          SherpaMnnDecodeOnlineStream(rec, s);
        }
        const SherpaMnnOnlineRecognizerResult *r = SherpaMnnGetOnlineStreamResult(rec, s);
        std::string txt = Trim(r && r->text ? r->text : "");
        if (r) SherpaMnnDestroyOnlineRecognizerResult(r);
        SherpaMnnDestroyOnlineStream(s);
        return txt;
      };

      if (!opts.vad_model.empty()) {
        std::ostringstream oss;
        for (size_t i = 0; i < vad_segments.size(); ++i) {
          std::string seg_txt = decode_oneshot(
              vad_segments[i].samples.data(),
              static_cast<int32_t>(vad_segments[i].samples.size()));
          if (!seg_txt.empty()) {
            if (oss.tellp() > 0) oss << " ";
            oss << seg_txt;
          }
        }
        transcript = oss.str();
      } else {
        transcript = decode_oneshot(
            audio.samples.data(), static_cast<int32_t>(audio.samples.size()));
      }
      auto t_dec1 = std::chrono::steady_clock::now();
      total_decode_ms =
          std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    }

    SherpaMnnDestroyOnlineRecognizer(rec);
  }

  const double rtf = (audio_dur_s > 0.0) ? (total_decode_ms / 1000.0) / audio_dur_s : 0.0;
  const MemoryMetrics mem = QueryProcessMemory();

  if (opts.json_output) {
    std::printf(
        "{\n"
        "  \"engine\": \"VoxNexus-sherpa-mnn\",\n"
        "  \"version\": \"%s\",\n"
        "  \"mode\": \"%s\",\n"
        "  \"vad_enabled\": %s,\n"
        "  \"vad_segments\": %zu,\n"
        "  \"audio_duration_s\": %.3f,\n"
        "  \"cold_model_load_ms\": %.2f,\n"
        "  \"vad_load_ms\": %.2f,\n"
        "  \"first_token_latency_ms\": %.2f,\n"
        "  \"first_token_audio_offset_s\": %.3f,\n"
        "  \"total_decode_ms\": %.2f,\n"
        "  \"rtf\": %.4f,\n"
        "  \"peak_rss_mb\": %.2f,\n"
        "  \"pss_or_footprint_mb\": %.2f,\n"
        "  \"text\": \"%s\"\n"
        "}\n",
        kVersion, opts.mode.c_str(), opts.vad_model.empty() ? "false" : "true",
        vad_segments.size(), audio_dur_s, cold_load_ms, vad_load_ms, first_token_ms,
        first_token_audio_s, total_decode_ms, rtf, mem.peak_rss_mb,
        mem.has_pss ? mem.pss_mb : mem.peak_rss_mb, JsonEscape(transcript).c_str());
  } else {
    std::printf("=== voxnexus-sherpa-mnn-cli v%s ===\n", kVersion);
    std::printf("Mode:                  %s%s\n", opts.mode.c_str(),
                opts.vad_model.empty() ? "" : " (+ Silero VAD)");
    std::printf("Audio Duration:        %.2f s (16000 Hz)\n", audio_dur_s);
    if (!opts.vad_model.empty()) {
      std::printf("VAD Speech Segments:   %zu (VAD load: %.2f ms)\n",
                  vad_segments.size(), vad_load_ms);
    }
    std::printf("Cold Model Load Time:  %.2f ms\n", cold_load_ms);
    if (opts.mode == "streaming") {
      if (first_token_ms >= 0.0) {
        std::printf("First-Token Latency:   %.2f ms (compute; emitted at %.2f s audio)\n",
                    first_token_ms, first_token_audio_s);
      } else {
        std::printf("First-Token Latency:   N/A (no speech tokens emitted)\n");
      }
    }
    std::printf("Total Decode Time:     %.2f ms\n", total_decode_ms);
    std::printf("Real-Time Factor:      %.4f\n", rtf);
    if (mem.has_pss) {
      std::printf("Peak Memory (RSS/PSS): %.2f MB RSS / %.2f MB PSS\n",
                  mem.peak_rss_mb, mem.pss_mb);
    } else {
      std::printf("Peak Memory (RSS):     %.2f MB\n", mem.peak_rss_mb);
    }
    std::printf("Transcription:         %s\n", transcript.c_str());
  }

  return 0;
}
