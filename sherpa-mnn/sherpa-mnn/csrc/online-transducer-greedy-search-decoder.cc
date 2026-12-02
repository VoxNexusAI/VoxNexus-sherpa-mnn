// sherpa-mnn/csrc/online-transducer-greedy-search-decoder.cc
//
// Copyright (c)  2023  Xiaomi Corporation
// Modifications Copyright (c) 2026 VoxNexus (Apache-2.0)
// Modified in VoxNexus-sherpa-mnn for zero-copy model loading and transducer inference optimization.

#include "sherpa-mnn/csrc/online-transducer-greedy-search-decoder.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "sherpa-mnn/csrc/macros.h"
#include "sherpa-mnn/csrc/math.h"
#include "sherpa-mnn/csrc/onnx-utils.h"

namespace sherpa_mnn {

static void UseCachedDecoderOut(
    const std::vector<OnlineTransducerDecoderResult> &results,
    MNN::Express::VARP decoder_out) {
  std::vector<int> shape = decoder_out->getInfo()->dim;
  float *dst = decoder_out->writeMap<float>();
  for (const auto &r : results) {
    if (r.decoder_out.get() != nullptr) {
      const float *src = r.decoder_out->readMap<float>();
      std::copy(src, src + shape[1], dst);
    }
    dst += shape[1];
  }
}

static void UpdateCachedDecoderOut(
    MNNAllocator *allocator, MNN::Express::VARP decoder_out,
    std::vector<OnlineTransducerDecoderResult> *results) {
  std::vector<int> shape = decoder_out->getInfo()->dim;
  std::array<int, 2> v_shape{1, shape[1]};

  const float *src = decoder_out->readMap<float>();
  for (auto &r : *results) {
    if (r.decoder_out.get() == nullptr) {
      r.decoder_out =
          MNNUtilsCreateTensor<float>(allocator, v_shape.data(), v_shape.size());
    }

    float *dst = r.decoder_out->writeMap<float>();
    std::copy(src, src + shape[1], dst);
    src += shape[1];
  }
}

OnlineTransducerDecoderResult
OnlineTransducerGreedySearchDecoder::GetEmptyResult() const {
  int32_t context_size = model_->ContextSize();
  int32_t blank_id = 0;  // always 0
  OnlineTransducerDecoderResult r;
  r.tokens.resize(context_size, -1);
  r.tokens.back() = blank_id;

  return r;
}

void OnlineTransducerGreedySearchDecoder::StripLeadingBlanks(
    OnlineTransducerDecoderResult *r) const {
  int32_t context_size = model_->ContextSize();

  auto start = r->tokens.begin() + context_size;
  auto end = r->tokens.end();

  r->tokens = std::vector<int>(start, end);
}

void OnlineTransducerGreedySearchDecoder::Decode(
    MNN::Express::VARP encoder_out,
    std::vector<OnlineTransducerDecoderResult> *result) {
  std::vector<int> encoder_out_shape = encoder_out->getInfo()->dim;

  if (encoder_out_shape[0] != static_cast<int32_t>(result->size())) {
    SHERPA_ONNX_LOGE(
        "Size mismatch! encoder_out.size(0) %d, result.size(0): %d",
        static_cast<int32_t>(encoder_out_shape[0]),
        static_cast<int32_t>(result->size()));
    exit(-1);
  }

  int32_t batch_size = static_cast<int32_t>(encoder_out_shape[0]);
  int32_t num_frames = static_cast<int32_t>(encoder_out_shape[1]);
  int32_t vocab_size = model_->VocabSize();

  MNN::Express::VARP decoder_out{nullptr};
  bool is_batch_decoder_out_cached = true;
  for (const auto &r : *result) {
    if (r.decoder_out.get() == nullptr) {
      is_batch_decoder_out_cached = false;
      break;
    }
  }

  if (is_batch_decoder_out_cached) {
    if (batch_size == 1) {
      decoder_out = (*result)[0].decoder_out;
    } else {
      auto &r = result->front();
      std::vector<int> decoder_out_shape = r.decoder_out->getInfo()->dim;
      decoder_out_shape[0] = batch_size;
      decoder_out = MNNUtilsCreateTensor<float>(
          model_->Allocator(), decoder_out_shape.data(),
          decoder_out_shape.size());
      UseCachedDecoderOut(*result, decoder_out);
    }
  } else {
    MNN::Express::VARP decoder_input = model_->BuildDecoderInput(*result);
    decoder_out = model_->RunDecoder(std::move(decoder_input));
  }

  for (int32_t t = 0; t != num_frames; ++t) {
    MNN::Express::VARP cur_encoder_out =
        GetEncoderOutFrame(model_->Allocator(), encoder_out, t);
    MNN::Express::VARP logit =
        model_->RunJoiner(std::move(cur_encoder_out), View(decoder_out));

    const float *p_logit = logit->readMap<float>();

    bool emitted = false;
    for (int32_t i = 0; i < batch_size; ++i, p_logit += vocab_size) {
      auto &r = (*result)[i];
      int32_t y = ArgMaxWithBlankPenalty(p_logit, vocab_size, blank_penalty_);
      if (y != 0 && y != unk_id_) {
        emitted = true;
        r.tokens.push_back(y);
        r.timestamps.push_back(t + r.frame_offset);
        r.num_trailing_blanks = 0;
        float inv_t = 1.0f / temperature_scale_;
        float lse = FastLogSumExp(p_logit, vocab_size, inv_t);
        r.ys_probs.push_back(p_logit[y] * inv_t - lse);
      } else {
        ++r.num_trailing_blanks;
      }
    }
    if (emitted) {
      MNN::Express::VARP decoder_input = model_->BuildDecoderInput(*result);
      decoder_out = model_->RunDecoder(std::move(decoder_input));
    }
  }

  if (batch_size == 1) {
    (*result)[0].decoder_out = decoder_out;
  } else {
    UpdateCachedDecoderOut(model_->Allocator(), decoder_out, result);
  }

  // Update frame_offset
  for (auto &r : *result) {
    r.frame_offset += num_frames;
  }
}

}  // namespace sherpa_mnn
