// sherpa-mnn/csrc/online-transducer-modified-beam-search-decoder.cc
//
// Copyright (c)  2023  Pingfeng Luo
// Copyright (c)  2023  Xiaomi Corporation
// Modifications Copyright (c) 2026 VoxNexus (Apache-2.0)
// Modified in VoxNexus-sherpa-mnn for zero-copy model loading and transducer inference optimization.

#include "sherpa-mnn/csrc/online-transducer-modified-beam-search-decoder.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "sherpa-mnn/csrc/log.h"
#include "sherpa-mnn/csrc/math.h"
#include "sherpa-mnn/csrc/onnx-utils.h"

namespace sherpa_mnn {

static void UseCachedDecoderOut(
    const std::vector<int32_t> &hyps_row_splits,
    const std::vector<OnlineTransducerDecoderResult> &results,
    MNN::Express::VARP decoder_out) {
  std::vector<int> shape = decoder_out->getInfo()->dim;

  float *dst = decoder_out->writeMap<float>();

  int32_t batch_size = static_cast<int32_t>(results.size());
  for (int32_t i = 0; i != batch_size; ++i) {
    int32_t num_hyps = hyps_row_splits[i + 1] - hyps_row_splits[i];
    if (num_hyps > 1 || nullptr == results[i].decoder_out.get()) {
      dst += num_hyps * shape[1];
      continue;
    }

    const float *src = results[i].decoder_out->readMap<float>();
    std::copy(src, src + shape[1], dst);
    dst += shape[1];
  }
}

static inline uint64_t PackContextKey(const std::vector<int> &ys,
                                      int32_t context_size) {
  const int32_t n = static_cast<int32_t>(ys.size());
  if (context_size == 2) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(ys[n - 2])) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(ys[n - 1]));
  }
  return static_cast<uint64_t>(static_cast<uint32_t>(ys[n - 1]));
}

OnlineTransducerDecoderResult
OnlineTransducerModifiedBeamSearchDecoder::GetEmptyResult() const {
  int32_t context_size = model_->ContextSize();
  int32_t blank_id = 0;  // always 0
  OnlineTransducerDecoderResult r;
  std::vector<int> blanks(context_size, -1);
  blanks.back() = blank_id;

  Hypotheses blank_hyp({{blanks, 0}});
  r.hyps = std::move(blank_hyp);
  r.tokens = std::move(blanks);
  r.decoder_cache = std::make_shared<DecoderOutCache>();
  return r;
}

void OnlineTransducerModifiedBeamSearchDecoder::StripLeadingBlanks(
    OnlineTransducerDecoderResult *r) const {
  int32_t context_size = model_->ContextSize();
  auto hyp = r->hyps.GetMostProbable(true);

  std::vector<int> tokens(hyp.ys.begin() + context_size, hyp.ys.end());
  r->tokens = std::move(tokens);
  r->timestamps = std::move(hyp.timestamps);

  // export per-token scores
  r->ys_probs = std::move(hyp.ys_probs);
  r->lm_probs = std::move(hyp.lm_probs);
  r->context_scores = std::move(hyp.context_scores);

  r->num_trailing_blanks = hyp.num_trailing_blanks;
}

void OnlineTransducerModifiedBeamSearchDecoder::Decode(
    MNN::Express::VARP encoder_out,
    std::vector<OnlineTransducerDecoderResult> *result) {
  Decode(std::move(encoder_out), nullptr, result);
}

void OnlineTransducerModifiedBeamSearchDecoder::Decode(
    MNN::Express::VARP encoder_out, OnlineStream **ss,
    std::vector<OnlineTransducerDecoderResult> *result) {
  std::vector<int> encoder_out_shape = encoder_out->getInfo()->dim;

  if (static_cast<int32_t>(encoder_out_shape[0]) !=
      static_cast<int32_t>(result->size())) {
    SHERPA_ONNX_LOGE(
        "Size mismatch! encoder_out.size(0) %d, result.size(0): %d\n",
        static_cast<int32_t>(encoder_out_shape[0]),
        static_cast<int32_t>(result->size()));
    exit(-1);
  }

  int32_t batch_size = static_cast<int32_t>(encoder_out_shape[0]);
  int32_t num_frames = static_cast<int32_t>(encoder_out_shape[1]);
  int32_t enc_dim = static_cast<int32_t>(encoder_out_shape[2]);
  int32_t vocab_size = model_->VocabSize();
  int32_t context_size = model_->ContextSize();
  const bool use_ctx_cache = (context_size == 1 || context_size == 2);
  const float *enc_all_ptr =
      (batch_size == 1) ? encoder_out->readMap<float>() : nullptr;

  std::vector<Hypotheses> cur;
  cur.reserve(batch_size);
  for (auto &r : *result) {
    if (use_ctx_cache && !r.decoder_cache) {
      r.decoder_cache = std::make_shared<DecoderOutCache>();
    }
    cur.push_back(std::move(r.hyps));
  }
  std::vector<Hypothesis> prev;
  MNN::Express::VARP step_decoder_out{nullptr};
  std::vector<uint64_t> last_keys;
  std::vector<uint64_t> cur_keys;

  for (int32_t t = 0; t != num_frames; ++t) {
    auto hyps_row_splits = GetHypsRowSplits(cur);
    int32_t num_hyps = hyps_row_splits.back();
    prev.clear();
    prev.reserve(num_hyps);
    for (auto &hyps : cur) {
      for (auto &h : hyps) {
        prev.push_back(std::move(h.second));
      }
    }
    cur.clear();
    cur.reserve(batch_size);

    MNN::Express::VARP decoder_out{nullptr};
    if (use_ctx_cache) {
      cur_keys.resize(num_hyps);
      struct MissItem {
        int32_t b;
        int32_t hyp_idx;
        uint64_t key;
      };
      std::vector<MissItem> misses;
      for (int32_t b = 0; b != batch_size; ++b) {
        auto &cache = *(*result)[b].decoder_cache;
        int32_t start = hyps_row_splits[b];
        int32_t end = hyps_row_splits[b + 1];
        for (int32_t i = start; i != end; ++i) {
          uint64_t key = PackContextKey(prev[i].ys, context_size);
          cur_keys[i] = key;
          if (cache.entries.find(key) == cache.entries.end()) {
            bool dup = false;
            for (const auto &m : misses) {
              if (m.b == b && m.key == key) {
                dup = true;
                break;
              }
            }
            if (!dup) {
              misses.push_back({b, i, key});
            }
          }
        }
      }

      if (!misses.empty()) {
        int32_t num_misses = static_cast<int32_t>(misses.size());
        std::array<int, 2> in_shape{num_misses, context_size};
        MNN::Express::VARP dec_in = MNNUtilsCreateTensor<int>(
            model_->Allocator(), in_shape.data(), in_shape.size());
        int *p_in = dec_in->writeMap<int>();
        for (const auto &m : misses) {
          const auto &ys = prev[m.hyp_idx].ys;
          std::copy(ys.end() - context_size, ys.end(), p_in);
          p_in += context_size;
        }
        MNN::Express::VARP miss_out = model_->RunDecoder(std::move(dec_in));
        int32_t out_dim = miss_out->getInfo()->dim[1];
        const float *p_out = miss_out->readMap<float>();
        for (int32_t m_idx = 0; m_idx != num_misses; ++m_idx) {
          const auto &m = misses[m_idx];
          auto &cache = *(*result)[m.b].decoder_cache;
          cache.dim = out_dim;
          const float *row_ptr = p_out + m_idx * out_dim;
          cache.entries.emplace(m.key,
                                std::vector<float>(row_ptr, row_ptr + out_dim));
        }
      }

      const bool use_padded_joiner =
          (batch_size == 1 && max_active_paths_ >= 1 &&
           max_active_paths_ <= 16 && num_hyps <= max_active_paths_);
      if (use_padded_joiner) {
        const int32_t pad_hyps = max_active_paths_;
        int32_t out_dim = (*result)[0].decoder_cache->dim;
        const auto *dec_buf_info =
            joiner_dec_buf_.get() ? joiner_dec_buf_->getInfo() : nullptr;
        if (dec_buf_info == nullptr || dec_buf_info->dim.size() != 2 ||
            dec_buf_info->dim[0] != pad_hyps ||
            dec_buf_info->dim[1] != out_dim) {
          std::array<int, 2> d_shape{pad_hyps, out_dim};
          joiner_dec_buf_ = MNNUtilsCreateTensor<float>(
              model_->Allocator(), d_shape.data(), d_shape.size());
          last_keys.clear();
        }
        if (cur_keys != last_keys) {
          float *dst = joiner_dec_buf_->writeMap<float>();
          const auto &entries = (*result)[0].decoder_cache->entries;
          for (int32_t i = 0; i != num_hyps; ++i) {
            const auto &vec = entries.find(cur_keys[i])->second;
            std::memcpy(dst + i * out_dim, vec.data(),
                        static_cast<size_t>(out_dim) * sizeof(float));
          }
          if (num_hyps < pad_hyps) {
            std::memset(dst + num_hyps * out_dim, 0,
                        static_cast<size_t>(pad_hyps - num_hyps) *
                            static_cast<size_t>(out_dim) * sizeof(float));
          }
          last_keys = cur_keys;
        }
      } else {
        if (step_decoder_out.get() == nullptr || cur_keys != last_keys) {
          int32_t out_dim = (*result)[0].decoder_cache->dim;
          std::array<int, 2> out_shape{num_hyps, out_dim};
          step_decoder_out = MNNUtilsCreateTensor<float>(
              model_->Allocator(), out_shape.data(), out_shape.size());
          float *dst = step_decoder_out->writeMap<float>();
          for (int32_t b = 0; b != batch_size; ++b) {
            const auto &entries = (*result)[b].decoder_cache->entries;
            int32_t start = hyps_row_splits[b];
            int32_t end = hyps_row_splits[b + 1];
            for (int32_t i = start; i != end; ++i) {
              const auto &vec = entries.find(cur_keys[i])->second;
              std::memcpy(dst, vec.data(),
                          static_cast<size_t>(out_dim) * sizeof(float));
              dst += out_dim;
            }
          }
          last_keys = cur_keys;
        }
        decoder_out = step_decoder_out;
      }
    } else {
      MNN::Express::VARP decoder_input = model_->BuildDecoderInput(prev);
      decoder_out = model_->RunDecoder(std::move(decoder_input));
      if (t == 0) {
        UseCachedDecoderOut(hyps_row_splits, *result, decoder_out);
      }
    }

    MNN::Express::VARP logit{nullptr};
    if (use_ctx_cache && batch_size == 1 && max_active_paths_ >= 1 &&
        max_active_paths_ <= 16 && num_hyps <= max_active_paths_) {
      const int32_t pad_hyps = max_active_paths_;
      const auto *enc_buf_info =
          joiner_enc_buf_.get() ? joiner_enc_buf_->getInfo() : nullptr;
      if (enc_buf_info == nullptr || enc_buf_info->dim.size() != 2 ||
          enc_buf_info->dim[0] != pad_hyps || enc_buf_info->dim[1] != enc_dim) {
        std::array<int, 2> e_shape{pad_hyps, enc_dim};
        joiner_enc_buf_ = MNNUtilsCreateTensor<float>(
            model_->Allocator(), e_shape.data(), e_shape.size());
      }
      float *e_dst = joiner_enc_buf_->writeMap<float>();
      const float *e_src = enc_all_ptr + t * enc_dim;
      for (int32_t i = 0; i != num_hyps; ++i) {
        std::memcpy(e_dst + i * enc_dim, e_src,
                    static_cast<size_t>(enc_dim) * sizeof(float));
      }
      if (num_hyps < pad_hyps) {
        std::memset(e_dst + num_hyps * enc_dim, 0,
                    static_cast<size_t>(pad_hyps - num_hyps) *
                        static_cast<size_t>(enc_dim) * sizeof(float));
      }
      logit = model_->RunJoiner(joiner_enc_buf_, joiner_dec_buf_);
    } else {
      MNN::Express::VARP cur_encoder_out =
          GetEncoderOutFrame(model_->Allocator(), encoder_out, t);
      if (num_hyps != batch_size) {
        cur_encoder_out =
            Repeat(model_->Allocator(), cur_encoder_out, hyps_row_splits);
      }
      logit =
          model_->RunJoiner(std::move(cur_encoder_out), View(decoder_out));
    }

    if (max_active_paths_ <= 16 && max_active_paths_ >= 1) {
      const float *p_logit = logit->readMap<float>();
      constexpr int32_t kMaxK = 16;

      struct BeamCand {
        float score;
        int32_t hyp_index;
        int32_t token;
        float raw_logit;
        float lse_unpen;
      };

      for (int32_t b = 0; b != batch_size; ++b) {
        int32_t frame_offset = (*result)[b].frame_offset;
        int32_t start = hyps_row_splits[b];
        int32_t end = hyps_row_splits[b + 1];

        BeamCand beam_top[kMaxK];
        int32_t beam_cnt = 0;

        for (int32_t i = start; i != end; ++i) {
          float prev_score = prev[i].log_prob;
          if (lm_ && shallow_fusion_) {
            prev_score += prev[i].lm_log_prob;
          }

          float lse_pen = 0.0f;
          float lse_unpen = 0.0f;
          float row_vals[kMaxK];
          int32_t row_cols[kMaxK];
          int32_t row_cnt = 0;
          const float *row_ptr = p_logit + i * vocab_size;

          RowLogSumExpTopK(row_ptr, vocab_size, blank_penalty_,
                           max_active_paths_, &lse_pen, &lse_unpen, row_vals,
                           row_cols, &row_cnt);

          const float row_offset = prev_score - lse_pen;
          for (int32_t c = 0; c != row_cnt; ++c) {
            float sc = row_vals[c] + row_offset;
            if (beam_cnt == max_active_paths_ &&
                sc <= beam_top[beam_cnt - 1].score) {
              continue;
            }
            int32_t ins =
                (beam_cnt < max_active_paths_) ? beam_cnt++ : (beam_cnt - 1);
            while (ins > 0 && sc > beam_top[ins - 1].score) {
              beam_top[ins] = beam_top[ins - 1];
              --ins;
            }
            int32_t tok = row_cols[c];
            beam_top[ins] = {sc, i, tok, row_ptr[tok], lse_unpen};
          }
        }

        Hypotheses hyps;
        for (int32_t c = 0; c != beam_cnt; ++c) {
          const auto &cand = beam_top[c];
          int32_t hyp_index = cand.hyp_index;
          int32_t new_token = cand.token;

          Hypothesis new_hyp = prev[hyp_index];
          const float prev_lm_log_prob = new_hyp.lm_log_prob;
          float context_score = 0;
          auto context_state = new_hyp.context_state;

          if (new_token != 0 && new_token != unk_id_) {
            new_hyp.ys.push_back(new_token);
            new_hyp.timestamps.push_back(t + frame_offset);
            new_hyp.num_trailing_blanks = 0;
            if (ss != nullptr && ss[b]->GetContextGraph() != nullptr) {
              auto context_res = ss[b]->GetContextGraph()->ForwardOneStep(
                  context_state, new_token, false /*strict mode*/);
              context_score = std::get<0>(context_res);
              new_hyp.context_state = std::get<1>(context_res);
            }
            if (lm_ && shallow_fusion_) {
              lm_->ComputeLMScoreSF(lm_scale_, &new_hyp);
            }
          } else {
            ++new_hyp.num_trailing_blanks;
          }

          if (lm_ && shallow_fusion_) {
            new_hyp.log_prob = cand.score + context_score - prev_lm_log_prob;
          } else {
            new_hyp.log_prob = cand.score + context_score;
          }

          if (new_token != 0 && new_token != unk_id_) {
            float y_prob;
            if (temperature_scale_ == 1.0f) {
              y_prob = cand.raw_logit - cand.lse_unpen;
            } else {
              float inv_t = 1.0f / temperature_scale_;
              float lse_t = FastLogSumExp(p_logit + hyp_index * vocab_size,
                                          vocab_size, inv_t);
              y_prob = cand.raw_logit * inv_t - lse_t;
            }
            new_hyp.ys_probs.push_back(y_prob);

            if (lm_ && shallow_fusion_) {
              float lm_prob = new_hyp.lm_log_prob - prev_lm_log_prob;
              if (lm_scale_ != 0.0f) {
                lm_prob /= lm_scale_;
              }
              new_hyp.lm_probs.push_back(lm_prob);
            }

            if (ss != nullptr && ss[b]->GetContextGraph() != nullptr) {
              new_hyp.context_scores.push_back(context_score);
            }
          }

          hyps.Add(std::move(new_hyp));
        }
        cur.push_back(std::move(hyps));
      }
      continue;
    }

    float *p_logit = logit->writeMap<float>();

    int32_t p_logit_items = vocab_size * num_hyps;
    std::vector<float> logit_with_temperature(p_logit_items);
    {
      std::copy(p_logit, p_logit + p_logit_items,
                logit_with_temperature.begin());
      for (float &elem : logit_with_temperature) {
        elem /= temperature_scale_;
      }
      LogSoftmax(logit_with_temperature.data(), vocab_size, num_hyps);
    }

    if (blank_penalty_ > 0.0) {
      SubtractBlank(p_logit, vocab_size, num_hyps, 0, blank_penalty_);
    }
    LogSoftmax(p_logit, vocab_size, num_hyps);

    float *p_logprob = p_logit;

    for (int32_t i = 0; i != num_hyps; ++i) {
      float log_prob = prev[i].log_prob;
      if (lm_ && shallow_fusion_) {
        log_prob += prev[i].lm_log_prob;
      }

      for (int32_t k = 0; k != vocab_size; ++k, ++p_logprob) {
        *p_logprob += log_prob;
      }
    }
    p_logprob = p_logit;

    for (int32_t b = 0; b != batch_size; ++b) {
      int32_t frame_offset = (*result)[b].frame_offset;
      int32_t start = hyps_row_splits[b];
      int32_t end = hyps_row_splits[b + 1];
      auto topk =
          TopkIndex(p_logprob, vocab_size * (end - start), max_active_paths_);

      Hypotheses hyps;
      for (auto k : topk) {
        int32_t hyp_index = k / vocab_size + start;
        int32_t new_token = k % vocab_size;

        Hypothesis new_hyp = prev[hyp_index];
        const float prev_lm_log_prob = new_hyp.lm_log_prob;
        float context_score = 0;
        auto context_state = new_hyp.context_state;

        if (new_token != 0 && new_token != unk_id_) {
          new_hyp.ys.push_back(new_token);
          new_hyp.timestamps.push_back(t + frame_offset);
          new_hyp.num_trailing_blanks = 0;
          if (ss != nullptr && ss[b]->GetContextGraph() != nullptr) {
            auto context_res = ss[b]->GetContextGraph()->ForwardOneStep(
                context_state, new_token, false /*strict mode*/);
            context_score = std::get<0>(context_res);
            new_hyp.context_state = std::get<1>(context_res);
          }
          if (lm_ && shallow_fusion_) {
            lm_->ComputeLMScoreSF(lm_scale_, &new_hyp);
          }
        } else {
          ++new_hyp.num_trailing_blanks;
        }
        if (lm_ && shallow_fusion_) {
          new_hyp.log_prob = p_logprob[k] + context_score - prev_lm_log_prob;
        } else {
          new_hyp.log_prob = p_logprob[k] + context_score;
        }

        if (new_token != 0 && new_token != unk_id_) {
          float y_prob = logit_with_temperature[start * vocab_size + k];
          new_hyp.ys_probs.push_back(y_prob);

          if (lm_ && shallow_fusion_) {
            float lm_prob = new_hyp.lm_log_prob - prev_lm_log_prob;

            if (lm_scale_ != 0.0) {
              lm_prob /= lm_scale_;
            }
            new_hyp.lm_probs.push_back(lm_prob);
          }

          if (ss != nullptr && ss[b]->GetContextGraph() != nullptr) {
            new_hyp.context_scores.push_back(context_score);
          }
        }

        hyps.Add(std::move(new_hyp));
      }
      cur.push_back(std::move(hyps));
      p_logprob += (end - start) * vocab_size;
    }
  }

  // classic lm rescore
  if (lm_ && !shallow_fusion_) {
    lm_->ComputeLMScore(lm_scale_, model_->ContextSize(), &cur);
  }

  for (int32_t b = 0; b != batch_size; ++b) {
    auto &hyps = cur[b];
    auto best_hyp = hyps.GetMostProbable(true);
    auto &r = (*result)[b];

    r.hyps = std::move(hyps);
    r.tokens = std::move(best_hyp.ys);
    r.num_trailing_blanks = best_hyp.num_trailing_blanks;
    r.frame_offset += num_frames;
  }
}

void OnlineTransducerModifiedBeamSearchDecoder::UpdateDecoderOut(
    OnlineTransducerDecoderResult *result) {
  if (static_cast<int32_t>(result->tokens.size()) == model_->ContextSize()) {
    result->decoder_out = MNN::Express::VARP{nullptr};
    return;
  }
  MNN::Express::VARP decoder_input = model_->BuildDecoderInput({*result});
  result->decoder_out = model_->RunDecoder(std::move(decoder_input));
}

}  // namespace sherpa_mnn
