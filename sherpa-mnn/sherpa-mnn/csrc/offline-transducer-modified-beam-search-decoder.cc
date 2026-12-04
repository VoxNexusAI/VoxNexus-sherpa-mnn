// sherpa-mnn/csrc/offline-transducer-modified-beam-search-decoder.cc
//
// Copyright (c)  2023  Xiaomi Corporation
// Modifications Copyright (c) 2026 VoxNexus (Apache-2.0)
// Modified in VoxNexus-sherpa-mnn for zero-copy model loading and transducer inference optimization.

#include "sherpa-mnn/csrc/offline-transducer-modified-beam-search-decoder.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sherpa-mnn/csrc/context-graph.h"
#include "sherpa-mnn/csrc/hypothesis.h"
#include "sherpa-mnn/csrc/log.h"
#include "sherpa-mnn/csrc/math.h"
#include "sherpa-mnn/csrc/onnx-utils.h"
#include "sherpa-mnn/csrc/packed-sequence.h"
#include "sherpa-mnn/csrc/slice.h"

namespace sherpa_mnn {

namespace {

struct OfflineDecoderOutCache {
  int32_t dim = 0;
  std::unordered_map<uint64_t, std::vector<float>> entries;
};

inline uint64_t PackOfflineContextKey(const std::vector<int> &ys,
                                      int32_t context_size) {
  const int32_t n = static_cast<int32_t>(ys.size());
  if (context_size == 2) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(ys[n - 2])) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(ys[n - 1]));
  }
  return static_cast<uint64_t>(static_cast<uint32_t>(ys[n - 1]));
}

struct OfflineBeamCand {
  float score;
  int32_t hyp_index;
  int32_t token;
};

}  // namespace

std::vector<OfflineTransducerDecoderResult>
OfflineTransducerModifiedBeamSearchDecoder::Decode(
    MNN::Express::VARP encoder_out, MNN::Express::VARP encoder_out_length,
    OfflineStream **ss /*=nullptr */, int32_t n /*= 0*/) {
  const auto &enc_shape = encoder_out->getInfo()->dim;
  const int32_t raw_batch_size = static_cast<int32_t>(enc_shape[0]);
  const int32_t enc_dim = static_cast<int32_t>(enc_shape[2]);
  const int32_t vocab_size = model_->VocabSize();
  const int32_t context_size = model_->ContextSize();
  const bool use_ctx_cache = (context_size == 1 || context_size == 2);

  if (ss != nullptr) {
    SHERPA_ONNX_CHECK_EQ(raw_batch_size, n);
  }

  std::vector<int> blanks(context_size, -1);
  blanks.back() = 0;

  // Fast path for single-utterance offline decoding (avoids PackPaddedSequence
  // tensor transposes/copies, caches stateless decoder outputs by context
  // suffix, reuses fixed-shape joiner buffers, and runs single-pass NEON TopK).
  if (raw_batch_size == 1) {
    int32_t num_frames = encoder_out_length->readMap<int>()[0];
    num_frames = std::max<int32_t>(
        0, std::min<int32_t>(num_frames, static_cast<int32_t>(enc_shape[1])));
    const float *enc_all_ptr = encoder_out->readMap<float>();

    ContextGraphPtr context_graph =
        (ss != nullptr) ? ss[0]->GetContextGraph() : nullptr;
    const ContextState *init_ctx_state =
        (context_graph != nullptr) ? context_graph->Root() : nullptr;

    std::vector<Hypotheses> cur;
    cur.emplace_back(Hypotheses({{blanks, 0, init_ctx_state}}));
    std::vector<Hypothesis> prev;

    OfflineDecoderOutCache cache;
    if (use_ctx_cache) {
      cache.entries.reserve(256);
    }

    MNN::Express::VARP joiner_enc_buf{nullptr};
    MNN::Express::VARP joiner_dec_buf{nullptr};
    MNN::Express::VARP step_decoder_out{nullptr};
    std::vector<uint64_t> last_keys;
    std::vector<uint64_t> cur_keys;

    for (int32_t t = 0; t != num_frames; ++t) {
      auto hyps_row_splits = GetHypsRowSplits(cur);
      const int32_t num_hyps = hyps_row_splits.back();

      prev.clear();
      prev.reserve(num_hyps);
      for (auto &h : cur[0]) {
        prev.push_back(std::move(h.second));
      }
      cur.clear();
      cur.reserve(1);

      const bool use_padded_joiner =
          (use_ctx_cache && max_active_paths_ >= 1 && max_active_paths_ <= 16 &&
           num_hyps <= max_active_paths_);

      MNN::Express::VARP decoder_out{nullptr};
      if (use_ctx_cache) {
        cur_keys.resize(num_hyps);
        struct MissItem {
          int32_t hyp_idx;
          uint64_t key;
        };
        std::vector<MissItem> misses;
        for (int32_t i = 0; i != num_hyps; ++i) {
          uint64_t key = PackOfflineContextKey(prev[i].ys, context_size);
          cur_keys[i] = key;
          if (cache.entries.find(key) == cache.entries.end()) {
            bool dup = false;
            for (const auto &m : misses) {
              if (m.key == key) {
                dup = true;
                break;
              }
            }
            if (!dup) {
              misses.push_back({i, key});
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
          cache.dim = out_dim;
          for (int32_t m_idx = 0; m_idx != num_misses; ++m_idx) {
            const float *row_ptr = p_out + m_idx * out_dim;
            cache.entries.emplace(misses[m_idx].key,
                                  std::vector<float>(row_ptr, row_ptr + out_dim));
          }
        }

        if (use_padded_joiner) {
          const int32_t pad_hyps = max_active_paths_;
          const int32_t out_dim = cache.dim;
          if (joiner_dec_buf.get() == nullptr) {
            std::array<int, 2> d_shape{pad_hyps, out_dim};
            joiner_dec_buf = MNNUtilsCreateTensor<float>(
                model_->Allocator(), d_shape.data(), d_shape.size());
            last_keys.clear();
          }
          if (cur_keys != last_keys) {
            float *dst = joiner_dec_buf->writeMap<float>();
            for (int32_t i = 0; i != num_hyps; ++i) {
              const auto &vec = cache.entries.find(cur_keys[i])->second;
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
            const int32_t out_dim = cache.dim;
            std::array<int, 2> out_shape{num_hyps, out_dim};
            step_decoder_out = MNNUtilsCreateTensor<float>(
                model_->Allocator(), out_shape.data(), out_shape.size());
            float *dst = step_decoder_out->writeMap<float>();
            for (int32_t i = 0; i != num_hyps; ++i) {
              const auto &vec = cache.entries.find(cur_keys[i])->second;
              std::memcpy(dst + i * out_dim, vec.data(),
                          static_cast<size_t>(out_dim) * sizeof(float));
            }
            last_keys = cur_keys;
          }
          decoder_out = step_decoder_out;
        }
      } else {
        auto decoder_input = model_->BuildDecoderInput(prev, num_hyps);
        decoder_out = model_->RunDecoder(std::move(decoder_input));
      }

      MNN::Express::VARP logit{nullptr};
      const float *e_src = enc_all_ptr + t * enc_dim;
      if (use_padded_joiner) {
        const int32_t pad_hyps = max_active_paths_;
        if (joiner_enc_buf.get() == nullptr) {
          std::array<int, 2> e_shape{pad_hyps, enc_dim};
          joiner_enc_buf = MNNUtilsCreateTensor<float>(
              model_->Allocator(), e_shape.data(), e_shape.size());
        }
        float *e_dst = joiner_enc_buf->writeMap<float>();
        for (int32_t i = 0; i != num_hyps; ++i) {
          std::memcpy(e_dst + i * enc_dim, e_src,
                      static_cast<size_t>(enc_dim) * sizeof(float));
        }
        if (num_hyps < pad_hyps) {
          std::memset(e_dst + num_hyps * enc_dim, 0,
                      static_cast<size_t>(pad_hyps - num_hyps) *
                          static_cast<size_t>(enc_dim) * sizeof(float));
        }
        logit = model_->RunJoiner(joiner_enc_buf, joiner_dec_buf);
      } else {
        std::array<int, 2> e_shape{num_hyps, enc_dim};
        MNN::Express::VARP cur_encoder_out = MNNUtilsCreateTensor<float>(
            model_->Allocator(), e_shape.data(), e_shape.size());
        float *e_dst = cur_encoder_out->writeMap<float>();
        for (int32_t i = 0; i != num_hyps; ++i) {
          std::memcpy(e_dst + i * enc_dim, e_src,
                      static_cast<size_t>(enc_dim) * sizeof(float));
        }
        logit = model_->RunJoiner(std::move(cur_encoder_out), View(decoder_out));
      }

      if (max_active_paths_ >= 1 && max_active_paths_ <= 16) {
        const float *p_logit = logit->readMap<float>();
        constexpr int32_t kMaxK = 16;
        OfflineBeamCand beam_top[kMaxK];
        int32_t beam_cnt = 0;

        for (int32_t i = 0; i != num_hyps; ++i) {
          const float prev_score = prev[i].log_prob;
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
            const float sc = row_vals[c] + row_offset;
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
            beam_top[ins] = {sc, i, row_cols[c]};
          }
        }

        Hypotheses hyps;
        for (int32_t c = 0; c != beam_cnt; ++c) {
          const auto &cand = beam_top[c];
          Hypothesis new_hyp = prev[cand.hyp_index];
          float context_score = 0.0f;
          auto context_state = new_hyp.context_state;
          if (cand.token != 0 && cand.token != unk_id_) {
            new_hyp.ys.push_back(cand.token);
            new_hyp.timestamps.push_back(t);
            if (context_graph != nullptr) {
              auto context_res =
                  context_graph->ForwardOneStep(context_state, cand.token);
              context_score = std::get<0>(context_res);
              new_hyp.context_state = std::get<1>(context_res);
            }
          }
          new_hyp.log_prob = cand.score + context_score;
          hyps.Add(std::move(new_hyp));
        }
        cur.push_back(std::move(hyps));
      } else {
        float *p_logit = logit->writeMap<float>();
        if (blank_penalty_ > 0.0f) {
          SubtractBlank(p_logit, vocab_size, num_hyps, 0, blank_penalty_);
        }
        LogSoftmax(p_logit, vocab_size, num_hyps);
        float *p_logprob = p_logit;
        for (int32_t i = 0; i != num_hyps; ++i) {
          const float log_prob = prev[i].log_prob;
          for (int32_t k = 0; k != vocab_size; ++k, ++p_logprob) {
            *p_logprob += log_prob;
          }
        }
        p_logprob = p_logit;
        auto topk = TopkIndex(p_logprob, vocab_size * num_hyps, max_active_paths_);
        Hypotheses hyps;
        for (auto k : topk) {
          int32_t hyp_index = k / vocab_size;
          int32_t new_token = k % vocab_size;
          Hypothesis new_hyp = prev[hyp_index];
          float context_score = 0.0f;
          auto context_state = new_hyp.context_state;
          if (new_token != 0 && new_token != unk_id_) {
            new_hyp.ys.push_back(new_token);
            new_hyp.timestamps.push_back(t);
            if (context_graph != nullptr) {
              auto context_res =
                  context_graph->ForwardOneStep(context_state, new_token);
              context_score = std::get<0>(context_res);
              new_hyp.context_state = std::get<1>(context_res);
            }
          }
          new_hyp.log_prob = p_logprob[k] + context_score;
          hyps.Add(std::move(new_hyp));
        }
        cur.push_back(std::move(hyps));
      }
    }

    if (context_graph != nullptr) {
      for (auto iter = cur[0].begin(); iter != cur[0].end(); ++iter) {
        auto context_res = context_graph->Finalize(iter->second.context_state);
        iter->second.log_prob += context_res.first;
        iter->second.context_state = context_res.second;
      }
    }

    if (lm_) {
      lm_->ComputeLMScore(lm_scale_, context_size, &cur);
    }

    std::vector<OfflineTransducerDecoderResult> ans(1);
    Hypothesis hyp = cur[0].GetMostProbable(true);
    ans[0].tokens = {hyp.ys.begin() + context_size, hyp.ys.end()};
    ans[0].timestamps = std::move(hyp.timestamps);
    return ans;
  }

  // Multi-utterance batch path (raw_batch_size > 1) with shared DecoderOutCache
  // and fused RowLogSumExpTopK beam search.
  PackedSequence packed_encoder_out = PackPaddedSequence(
      model_->Allocator(), encoder_out, encoder_out_length);

  int32_t batch_size =
      static_cast<int32_t>(packed_encoder_out.sorted_indexes.size());

  std::deque<Hypotheses> finalized;
  std::vector<Hypotheses> cur;
  std::vector<Hypothesis> prev;

  std::vector<ContextGraphPtr> context_graphs(batch_size, nullptr);

  for (int32_t i = 0; i < batch_size; ++i) {
    const ContextState *context_state = nullptr;
    if (ss != nullptr) {
      context_graphs[i] =
          ss[packed_encoder_out.sorted_indexes[i]]->GetContextGraph();
      if (context_graphs[i] != nullptr)
        context_state = context_graphs[i]->Root();
    }
    Hypotheses blank_hyp({{blanks, 0, context_state}});
    cur.emplace_back(std::move(blank_hyp));
  }

  OfflineDecoderOutCache shared_cache;
  if (use_ctx_cache) {
    shared_cache.entries.reserve(512);
  }
  MNN::Express::VARP step_decoder_out{nullptr};
  std::vector<uint64_t> last_keys;
  std::vector<uint64_t> cur_keys;

  int32_t start = 0;
  int32_t t = 0;
  for (auto cur_n : packed_encoder_out.batch_sizes) {
    MNN::Express::VARP cur_encoder_out = packed_encoder_out.Get(start, cur_n);
    start += cur_n;

    if (cur_n < static_cast<int32_t>(cur.size())) {
      for (int32_t k = static_cast<int32_t>(cur.size()) - 1; k >= cur_n; --k) {
        finalized.push_front(std::move(cur[k]));
      }
      cur.erase(cur.begin() + cur_n, cur.end());
    }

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
    cur.reserve(cur_n);

    MNN::Express::VARP decoder_out{nullptr};
    if (use_ctx_cache) {
      cur_keys.resize(num_hyps);
      struct MissItem {
        int32_t hyp_idx;
        uint64_t key;
      };
      std::vector<MissItem> misses;
      for (int32_t i = 0; i != num_hyps; ++i) {
        uint64_t key = PackOfflineContextKey(prev[i].ys, context_size);
        cur_keys[i] = key;
        if (shared_cache.entries.find(key) == shared_cache.entries.end()) {
          bool dup = false;
          for (const auto &m : misses) {
            if (m.key == key) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            misses.push_back({i, key});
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
        shared_cache.dim = out_dim;
        for (int32_t m_idx = 0; m_idx != num_misses; ++m_idx) {
          const float *row_ptr = p_out + m_idx * out_dim;
          shared_cache.entries.emplace(
              misses[m_idx].key, std::vector<float>(row_ptr, row_ptr + out_dim));
        }
      }

      if (step_decoder_out.get() == nullptr || cur_keys != last_keys) {
        int32_t out_dim = shared_cache.dim;
        std::array<int, 2> out_shape{num_hyps, out_dim};
        step_decoder_out = MNNUtilsCreateTensor<float>(
            model_->Allocator(), out_shape.data(), out_shape.size());
        float *dst = step_decoder_out->writeMap<float>();
        for (int32_t i = 0; i != num_hyps; ++i) {
          const auto &vec = shared_cache.entries.find(cur_keys[i])->second;
          std::memcpy(dst + i * out_dim, vec.data(),
                      static_cast<size_t>(out_dim) * sizeof(float));
        }
        last_keys = cur_keys;
      }
      decoder_out = step_decoder_out;
    } else {
      auto decoder_input = model_->BuildDecoderInput(prev, num_hyps);
      decoder_out = model_->RunDecoder(std::move(decoder_input));
    }

    cur_encoder_out =
        Repeat(model_->Allocator(), cur_encoder_out, hyps_row_splits);

    MNN::Express::VARP logit =
        model_->RunJoiner(std::move(cur_encoder_out), View(decoder_out));

    if (max_active_paths_ >= 1 && max_active_paths_ <= 16) {
      const float *p_logit = logit->readMap<float>();
      constexpr int32_t kMaxK = 16;

      for (int32_t b = 0; b != cur_n; ++b) {
        int32_t h_start = hyps_row_splits[b];
        int32_t h_end = hyps_row_splits[b + 1];
        OfflineBeamCand beam_top[kMaxK];
        int32_t beam_cnt = 0;

        for (int32_t i = h_start; i != h_end; ++i) {
          const float prev_score = prev[i].log_prob;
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
            const float sc = row_vals[c] + row_offset;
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
            beam_top[ins] = {sc, i, row_cols[c]};
          }
        }

        Hypotheses hyps;
        for (int32_t c = 0; c != beam_cnt; ++c) {
          const auto &cand = beam_top[c];
          Hypothesis new_hyp = prev[cand.hyp_index];
          float context_score = 0.0f;
          auto context_state = new_hyp.context_state;
          if (cand.token != 0 && cand.token != unk_id_) {
            new_hyp.ys.push_back(cand.token);
            new_hyp.timestamps.push_back(t);
            if (context_graphs[b] != nullptr) {
              auto context_res =
                  context_graphs[b]->ForwardOneStep(context_state, cand.token);
              context_score = std::get<0>(context_res);
              new_hyp.context_state = std::get<1>(context_res);
            }
          }
          new_hyp.log_prob = cand.score + context_score;
          hyps.Add(std::move(new_hyp));
        }
        cur.push_back(std::move(hyps));
      }
      ++t;
      continue;
    }

    float *p_logit = logit->writeMap<float>();
    if (blank_penalty_ > 0.0) {
      SubtractBlank(p_logit, vocab_size, num_hyps, 0, blank_penalty_);
    }
    LogSoftmax(p_logit, vocab_size, num_hyps);

    float *p_logprob = p_logit;
    for (int32_t i = 0; i != num_hyps; ++i) {
      float log_prob = prev[i].log_prob;
      for (int32_t k = 0; k != vocab_size; ++k, ++p_logprob) {
        *p_logprob += log_prob;
      }
    }
    p_logprob = p_logit;

    for (int32_t i = 0; i != cur_n; ++i) {
      int32_t h_start = hyps_row_splits[i];
      int32_t h_end = hyps_row_splits[i + 1];
      auto topk = TopkIndex(p_logprob, vocab_size * (h_end - h_start),
                            max_active_paths_);

      Hypotheses hyps;
      for (auto k : topk) {
        int32_t hyp_index = k / vocab_size + h_start;
        int32_t new_token = k % vocab_size;
        Hypothesis new_hyp = prev[hyp_index];

        float context_score = 0;
        auto context_state = new_hyp.context_state;
        if (new_token != 0 && new_token != unk_id_) {
          new_hyp.ys.push_back(new_token);
          new_hyp.timestamps.push_back(t);
          if (context_graphs[i] != nullptr) {
            auto context_res =
                context_graphs[i]->ForwardOneStep(context_state, new_token);
            context_score = std::get<0>(context_res);
            new_hyp.context_state = std::get<1>(context_res);
          }
        }

        new_hyp.log_prob = p_logprob[k] + context_score;
        hyps.Add(std::move(new_hyp));
      }
      p_logprob += (h_end - h_start) * vocab_size;
      cur.push_back(std::move(hyps));
    }

    ++t;
  }

  for (auto &h : finalized) {
    cur.push_back(std::move(h));
  }

  for (int32_t i = 0; i < static_cast<int32_t>(cur.size()); ++i) {
    for (auto iter = cur[i].begin(); iter != cur[i].end(); ++iter) {
      if (context_graphs[i] != nullptr) {
        auto context_res =
            context_graphs[i]->Finalize(iter->second.context_state);
        iter->second.log_prob += context_res.first;
        iter->second.context_state = context_res.second;
      }
    }
  }

  if (lm_) {
    lm_->ComputeLMScore(lm_scale_, context_size, &cur);
  }

  std::vector<OfflineTransducerDecoderResult> unsorted_ans(batch_size);
  for (int32_t i = 0; i != batch_size; ++i) {
    Hypothesis hyp = cur[i].GetMostProbable(true);

    auto &r = unsorted_ans[packed_encoder_out.sorted_indexes[i]];

    r.tokens = {hyp.ys.begin() + context_size, hyp.ys.end()};
    r.timestamps = std::move(hyp.timestamps);
  }

  return unsorted_ans;
}

}  // namespace sherpa_mnn
