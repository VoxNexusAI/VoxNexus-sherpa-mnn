// sherpa-mnn/csrc/offline-transducer-greedy-search-decoder.cc
//
// Copyright (c)  2023  Xiaomi Corporation
// Modifications Copyright (c) 2026 VoxNexus (Apache-2.0)
// Modified in VoxNexus-sherpa-mnn for zero-copy model loading and transducer inference optimization.

#include "sherpa-mnn/csrc/offline-transducer-greedy-search-decoder.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sherpa-mnn/csrc/math.h"
#include "sherpa-mnn/csrc/onnx-utils.h"
#include "sherpa-mnn/csrc/packed-sequence.h"
#include "sherpa-mnn/csrc/slice.h"

namespace sherpa_mnn {

std::vector<OfflineTransducerDecoderResult>
OfflineTransducerGreedySearchDecoder::Decode(MNN::Express::VARP encoder_out,
                                             MNN::Express::VARP encoder_out_length,
                                             OfflineStream ** /*ss = nullptr*/,
                                             int32_t /*n = 0*/) {
  const auto &enc_shape = encoder_out->getInfo()->dim;
  const int32_t raw_batch_size = static_cast<int32_t>(enc_shape[0]);
  const int32_t enc_dim = static_cast<int32_t>(enc_shape[2]);
  const int32_t vocab_size = model_->VocabSize();
  const int32_t context_size = model_->ContextSize();

  if (raw_batch_size == 1) {
    int32_t num_frames = encoder_out_length->readMap<int>()[0];
    num_frames = std::max<int32_t>(
        0, std::min<int32_t>(num_frames, static_cast<int32_t>(enc_shape[1])));
    const float *enc_all_ptr = encoder_out->readMap<float>();

    std::vector<OfflineTransducerDecoderResult> ans(1);
    ans[0].tokens.resize(context_size, -1);
    ans[0].tokens.back() = 0;

    auto decoder_input = model_->BuildDecoderInput(ans, 1);
    MNN::Express::VARP decoder_out = model_->RunDecoder(std::move(decoder_input));
    const int32_t out_dim = decoder_out->getInfo()->dim[1];

    const bool use_ctx_cache = (context_size == 1 || context_size == 2);
    std::unordered_map<uint64_t, std::vector<float>> dec_cache;
    auto pack_key = [&](const std::vector<int> &ys) -> uint64_t {
      const int32_t sz = static_cast<int32_t>(ys.size());
      if (context_size == 2) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(ys[sz - 2])) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(ys[sz - 1]));
      }
      return static_cast<uint64_t>(static_cast<uint32_t>(ys[sz - 1]));
    };

    std::array<int, 2> d_shape{1, out_dim};
    MNN::Express::VARP joiner_dec_buf = MNNUtilsCreateTensor<float>(
        model_->Allocator(), d_shape.data(), d_shape.size());
    {
      const float *p_dec = decoder_out->readMap<float>();
      std::memcpy(joiner_dec_buf->writeMap<float>(), p_dec,
                  static_cast<size_t>(out_dim) * sizeof(float));
      if (use_ctx_cache) {
        dec_cache.emplace(pack_key(ans[0].tokens),
                          std::vector<float>(p_dec, p_dec + out_dim));
      }
    }

    std::array<int, 2> e_shape{1, enc_dim};
    MNN::Express::VARP joiner_enc_buf = MNNUtilsCreateTensor<float>(
        model_->Allocator(), e_shape.data(), e_shape.size());

    for (int32_t t = 0; t != num_frames; ++t) {
      std::memcpy(joiner_enc_buf->writeMap<float>(), enc_all_ptr + t * enc_dim,
                  static_cast<size_t>(enc_dim) * sizeof(float));
      MNN::Express::VARP logit = model_->RunJoiner(joiner_enc_buf, joiner_dec_buf);
      const float *p_logit = logit->readMap<float>();
      const int32_t y = ArgMaxWithBlankPenalty(p_logit, vocab_size, blank_penalty_);
      if (y != 0 && y != unk_id_) {
        ans[0].tokens.push_back(y);
        ans[0].timestamps.push_back(t);
        if (use_ctx_cache) {
          const uint64_t key = pack_key(ans[0].tokens);
          auto it = dec_cache.find(key);
          if (it != dec_cache.end()) {
            std::memcpy(joiner_dec_buf->writeMap<float>(), it->second.data(),
                        static_cast<size_t>(out_dim) * sizeof(float));
          } else {
            MNN::Express::VARP next_in = model_->BuildDecoderInput(ans, 1);
            MNN::Express::VARP next_out = model_->RunDecoder(std::move(next_in));
            const float *p_dec = next_out->readMap<float>();
            std::memcpy(joiner_dec_buf->writeMap<float>(), p_dec,
                        static_cast<size_t>(out_dim) * sizeof(float));
            dec_cache.emplace(key, std::vector<float>(p_dec, p_dec + out_dim));
          }
        } else {
          MNN::Express::VARP next_in = model_->BuildDecoderInput(ans, 1);
          MNN::Express::VARP next_out = model_->RunDecoder(std::move(next_in));
          std::memcpy(joiner_dec_buf->writeMap<float>(),
                      next_out->readMap<float>(),
                      static_cast<size_t>(out_dim) * sizeof(float));
        }
      }
    }

    ans[0].tokens = {ans[0].tokens.begin() + context_size, ans[0].tokens.end()};
    return ans;
  }

  PackedSequence packed_encoder_out = PackPaddedSequence(
      model_->Allocator(), encoder_out, encoder_out_length);

  int32_t batch_size =
      static_cast<int32_t>(packed_encoder_out.sorted_indexes.size());

  std::vector<OfflineTransducerDecoderResult> ans(batch_size);
  for (auto &r : ans) {
    r.tokens.resize(context_size, -1);
    r.tokens.back() = 0;
  }

  auto decoder_input = model_->BuildDecoderInput(ans, ans.size());
  MNN::Express::VARP decoder_out = model_->RunDecoder(std::move(decoder_input));

  int32_t start = 0;
  int32_t t = 0;
  for (auto cur_n : packed_encoder_out.batch_sizes) {
    MNN::Express::VARP cur_encoder_out = packed_encoder_out.Get(start, cur_n);
    MNN::Express::VARP cur_decoder_out =
        Slice(model_->Allocator(), decoder_out, 0, cur_n);
    start += cur_n;
    MNN::Express::VARP logit =
        model_->RunJoiner(std::move(cur_encoder_out), std::move(cur_decoder_out));
    const float *p_logit = logit->readMap<float>();
    bool emitted = false;
    for (int32_t i = 0; i != cur_n; ++i) {
      int32_t y = ArgMaxWithBlankPenalty(p_logit, vocab_size, blank_penalty_);
      p_logit += vocab_size;
      if (y != 0 && y != unk_id_) {
        ans[i].tokens.push_back(y);
        ans[i].timestamps.push_back(t);
        emitted = true;
      }
    }
    if (emitted) {
      MNN::Express::VARP next_in = model_->BuildDecoderInput(ans, cur_n);
      decoder_out = model_->RunDecoder(std::move(next_in));
    }
    ++t;
  }

  for (auto &r : ans) {
    r.tokens = {r.tokens.begin() + context_size, r.tokens.end()};
  }

  std::vector<OfflineTransducerDecoderResult> unsorted_ans(batch_size);
  for (int32_t i = 0; i != batch_size; ++i) {
    unsorted_ans[packed_encoder_out.sorted_indexes[i]] = std::move(ans[i]);
  }

  return unsorted_ans;
}

}  // namespace sherpa_mnn
