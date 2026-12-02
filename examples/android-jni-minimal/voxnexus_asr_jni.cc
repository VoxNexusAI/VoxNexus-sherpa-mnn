// examples/android-jni-minimal/voxnexus_asr_jni.cc
//
// Copyright (c) 2026 VoxNexus
// Licensed under the Apache License, Version 2.0

#include <jni.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "sherpa-mnn/c-api/c-api.h"

namespace {

float InferDefaultBlankPenalty(const std::string &tokens_path) {
  FILE *fp = std::fopen(tokens_path.c_str(), "rb");
  if (!fp) return 0.0f;
  uint8_t buf[8192];
  int cjk_count = 0;
  size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
    for (size_t i = 0; i + 2 < n; ++i) {
      if (buf[i] >= 0xE4 && buf[i] <= 0xE9 &&
          (buf[i + 1] & 0xC0) == 0x80 &&
          (buf[i + 2] & 0xC0) == 0x80) {
        if (++cjk_count >= 16) {
          std::fclose(fp);
          return 0.6f;
        }
        i += 2;
      }
    }
  }
  std::fclose(fp);
  return 0.0f;
}

struct NativeAsrHandle {
  const SherpaMnnOnlineRecognizer *recognizer = nullptr;
  const SherpaMnnOnlineStream *stream = nullptr;
};

std::string JStringToStd(JNIEnv *env, jstring jstr) {
  if (!jstr) return "";
  const char *utf = env->GetStringUTFChars(jstr, nullptr);
  std::string out(utf ? utf : "");
  if (utf) env->ReleaseStringUTFChars(jstr, utf);
  return out;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_ai_voxnexus_asr_VoxNexusAsrEngine_nativeCreate(
    JNIEnv *env, jobject /*thiz*/, jstring jmodel_dir, jint num_threads) {
  std::string dir = JStringToStd(env, jmodel_dir);
  std::string enc = dir + "/encoder.mnn";
  std::string dec = dir + "/decoder.mnn";
  std::string joi = dir + "/joiner.mnn";
  std::string tok = dir + "/tokens.txt";

  SherpaMnnOnlineRecognizerConfig cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.feat_config.sample_rate = 16000;
  cfg.feat_config.feature_dim = 80;
  cfg.model_config.transducer.encoder = enc.c_str();
  cfg.model_config.transducer.decoder = dec.c_str();
  cfg.model_config.transducer.joiner = joi.c_str();
  cfg.model_config.tokens = tok.c_str();
  cfg.model_config.num_threads = (num_threads > 0) ? num_threads : 2;
  cfg.model_config.provider = "cpu";
  cfg.model_config.model_type = "zipformer2";
  cfg.decoding_method = "modified_beam_search";
  cfg.max_active_paths = 4;
  cfg.blank_penalty = InferDefaultBlankPenalty(tok);

  const SherpaMnnOnlineRecognizer *rec = SherpaMnnCreateOnlineRecognizer(&cfg);
  if (!rec) return 0;

  auto *handle = new NativeAsrHandle();
  handle->recognizer = rec;
  handle->stream = SherpaMnnCreateOnlineStream(rec);
  return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_voxnexus_asr_VoxNexusAsrEngine_nativeAcceptWaveform(
    JNIEnv *env, jobject /*thiz*/, jlong ptr, jfloatArray jsamples, jboolean is_last) {
  auto *h = reinterpret_cast<NativeAsrHandle *>(ptr);
  if (!h || !h->recognizer || !h->stream) return env->NewStringUTF("");

  if (jsamples) {
    jsize n = env->GetArrayLength(jsamples);
    if (n > 0) {
      jfloat *elems = env->GetFloatArrayElements(jsamples, nullptr);
      SherpaMnnOnlineStreamAcceptWaveform(h->stream, 16000, elems, n);
      env->ReleaseFloatArrayElements(jsamples, elems, JNI_ABORT);
    }
  }

  if (is_last) {
    std::vector<float> tail(24000, 0.0f);  // 1.5s tail flush matching official C48 model card
    SherpaMnnOnlineStreamAcceptWaveform(h->stream, 16000, tail.data(),
                                        static_cast<int32_t>(tail.size()));
    SherpaMnnOnlineStreamInputFinished(h->stream);
  }

  while (SherpaMnnIsOnlineStreamReady(h->recognizer, h->stream)) {
    SherpaMnnDecodeOnlineStream(h->recognizer, h->stream);
  }

  const SherpaMnnOnlineRecognizerResult *res =
      SherpaMnnGetOnlineStreamResult(h->recognizer, h->stream);
  std::string text = (res && res->text) ? res->text : "";
  if (res) SherpaMnnDestroyOnlineRecognizerResult(res);
  return env->NewStringUTF(text.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_ai_voxnexus_asr_VoxNexusAsrEngine_nativeReset(
    JNIEnv * /*env*/, jobject /*thiz*/, jlong ptr) {
  auto *h = reinterpret_cast<NativeAsrHandle *>(ptr);
  if (!h || !h->recognizer) return;
  if (h->stream) SherpaMnnDestroyOnlineStream(h->stream);
  h->stream = SherpaMnnCreateOnlineStream(h->recognizer);
}

extern "C" JNIEXPORT void JNICALL
Java_ai_voxnexus_asr_VoxNexusAsrEngine_nativeDestroy(
    JNIEnv * /*env*/, jobject /*thiz*/, jlong ptr) {
  auto *h = reinterpret_cast<NativeAsrHandle *>(ptr);
  if (!h) return;
  if (h->stream) SherpaMnnDestroyOnlineStream(h->stream);
  if (h->recognizer) SherpaMnnDestroyOnlineRecognizer(h->recognizer);
  delete h;
}
