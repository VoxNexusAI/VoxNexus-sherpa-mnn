/*
 * examples/c-api-minimal/main.c
 *
 * Copyright (c) 2026 VoxNexus
 * Licensed under the Apache License, Version 2.0
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sherpa-mnn/c-api/c-api.h"

static float infer_default_blank_penalty(const char *tokens_path) {
  FILE *fp = fopen(tokens_path, "rb");
  if (!fp) return 0.0f;
  uint8_t buf[8192];
  int cjk_count = 0;
  size_t n = 0;
  while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) {
    for (size_t i = 0; i + 2 < n; ++i) {
      if (buf[i] >= 0xE4 && buf[i] <= 0xE9 &&
          (buf[i + 1] & 0xC0) == 0x80 &&
          (buf[i + 2] & 0xC0) == 0x80) {
        if (++cjk_count >= 16) {
          fclose(fp);
          return 0.6f;
        }
        i += 2;
      }
    }
  }
  fclose(fp);
  return 0.0f;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr,
            "Usage: %s <model_dir> <wav_16k.wav> [streaming|offline]\n"
            "  Download gated model weights first from:\n"
            "    https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1\n"
            "    https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1\n",
            argv[0]);
    return 1;
  }

  const char *model_dir = argv[1];
  const char *wav_path = argv[2];
  const char *mode = (argc >= 4) ? argv[3] : "streaming";

  char encoder[1024], decoder[1024], joiner[1024], tokens[1024];
  snprintf(encoder, sizeof(encoder), "%s/encoder.mnn", model_dir);
  snprintf(decoder, sizeof(decoder), "%s/decoder.mnn", model_dir);
  snprintf(joiner, sizeof(joiner), "%s/joiner.mnn", model_dir);
  snprintf(tokens, sizeof(tokens), "%s/tokens.txt", model_dir);

  const SherpaMnnWave *wave = SherpaMnnReadWave(wav_path);
  if (!wave) {
    fprintf(stderr, "Failed to read 16-bit mono WAV: %s\n", wav_path);
    return 2;
  }

  SherpaMnnOnlineRecognizerConfig cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.feat_config.sample_rate = 16000;
  cfg.feat_config.feature_dim = 80;
  cfg.model_config.transducer.encoder = encoder;
  cfg.model_config.transducer.decoder = decoder;
  cfg.model_config.transducer.joiner = joiner;
  cfg.model_config.tokens = tokens;
  cfg.model_config.num_threads = 2;
  cfg.model_config.provider = "cpu";
  cfg.model_config.model_type = "zipformer2";
  cfg.decoding_method = "modified_beam_search";
  cfg.max_active_paths = 4;
  cfg.blank_penalty = infer_default_blank_penalty(tokens);

  const SherpaMnnOnlineRecognizer *rec = SherpaMnnCreateOnlineRecognizer(&cfg);
  if (!rec) {
    fprintf(stderr, "Failed to create recognizer from %s\n", model_dir);
    SherpaMnnFreeWave(wave);
    return 3;
  }

  const SherpaMnnOnlineStream *stream = SherpaMnnCreateOnlineStream(rec);
  static float tail_padding[24000]; /* 1.5 s tail silence at 16 kHz */
  memset(tail_padding, 0, sizeof(tail_padding));

  if (strcmp(mode, "offline") == 0) {
    SherpaMnnOnlineStreamAcceptWaveform(stream, wave->sample_rate,
                                        wave->samples, wave->num_samples);
    SherpaMnnOnlineStreamAcceptWaveform(stream, 16000, tail_padding, 24000);
    SherpaMnnOnlineStreamInputFinished(stream);
    while (SherpaMnnIsOnlineStreamReady(rec, stream)) {
      SherpaMnnDecodeOnlineStream(rec, stream);
    }
  } else {
    const int chunk = 960; /* 60 ms at 16 kHz */
    for (int pos = 0; pos < wave->num_samples; pos += chunk) {
      int n = (pos + chunk <= wave->num_samples) ? chunk : (wave->num_samples - pos);
      SherpaMnnOnlineStreamAcceptWaveform(stream, wave->sample_rate,
                                          wave->samples + pos, n);
      while (SherpaMnnIsOnlineStreamReady(rec, stream)) {
        SherpaMnnDecodeOnlineStream(rec, stream);
      }
    }
    SherpaMnnOnlineStreamAcceptWaveform(stream, 16000, tail_padding, 24000);
    SherpaMnnOnlineStreamInputFinished(stream);
    while (SherpaMnnIsOnlineStreamReady(rec, stream)) {
      SherpaMnnDecodeOnlineStream(rec, stream);
    }
  }

  const SherpaMnnOnlineRecognizerResult *res =
      SherpaMnnGetOnlineStreamResult(rec, stream);
  printf("[%s] %s\n", mode, (res && res->text) ? res->text : "");

  if (res) SherpaMnnDestroyOnlineRecognizerResult(res);
  SherpaMnnDestroyOnlineStream(stream);
  SherpaMnnDestroyOnlineRecognizer(rec);
  SherpaMnnFreeWave(wave);
  return 0;
}
