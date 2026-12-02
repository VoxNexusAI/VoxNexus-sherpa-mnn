/**
 * Copyright (c)  2022  Xiaomi Corporation (authors: Daniel Povey)
 * Copyright (c)  2023                     (Pingfeng Luo)
 *
 */
// Modifications Copyright (c) 2026 VoxNexus (Apache-2.0)
// Modified in VoxNexus-sherpa-mnn for zero-copy model loading and transducer inference optimization.
// This file is copied from k2/csrc/utils.h
#ifndef SHERPA_ONNX_CSRC_MATH_H_
#define SHERPA_ONNX_CSRC_MATH_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace sherpa_mnn {

// logf(FLT_EPSILON)
#define SHERPA_ONNX_MIN_LOG_DIFF_FLOAT -15.9423847198486328125f

// log(DBL_EPSILON)
#define SHERPA_ONNX_MIN_LOG_DIFF_DOUBLE \
  -36.0436533891171535515240975655615329742431640625

template <typename T>
struct LogAdd;

template <>
struct LogAdd<double> {
  double operator()(double x, double y) const {
    double diff;

    if (x < y) {
      diff = x - y;
      x = y;
    } else {
      diff = y - x;
    }
    // diff is negative.  x is now the larger one.

    if (diff >= SHERPA_ONNX_MIN_LOG_DIFF_DOUBLE) {
      double res;
      res = x + log1p(exp(diff));
      return res;
    }

    return x;  // return the larger one.
  }
};

template <>
struct LogAdd<float> {
  float operator()(float x, float y) const {
    float diff;

    if (x < y) {
      diff = x - y;
      x = y;
    } else {
      diff = y - x;
    }
    // diff is negative.  x is now the larger one.

    if (diff >= SHERPA_ONNX_MIN_LOG_DIFF_DOUBLE) {
      float res;
      res = x + log1pf(expf(diff));
      return res;
    }

    return x;  // return the larger one.
  }
};

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
namespace detail {

inline float NeonMaxV(float32x4_t v) {
#if defined(__aarch64__)
  return vmaxvq_f32(v);
#else
  float32x2_t p = vpmax_f32(vget_low_f32(v), vget_high_f32(v));
  p = vpmax_f32(p, p);
  return vget_lane_f32(p, 0);
#endif
}

inline float NeonSumV(float32x4_t v) {
#if defined(__aarch64__)
  return vaddvq_f32(v);
#else
  float32x2_t p = vpadd_f32(vget_low_f32(v), vget_high_f32(v));
  p = vpadd_f32(p, p);
  return vget_lane_f32(p, 0);
#endif
}

inline bool NeonAnyTrue(uint32x4_t m) {
#if defined(__aarch64__)
  return vmaxvq_u32(m) != 0;
#else
  uint32x2_t o = vorr_u32(vget_low_u32(m), vget_high_u32(m));
  return (vget_lane_u32(o, 0) | vget_lane_u32(o, 1)) != 0;
#endif
}

// Accurate Cephes range-reduced expf(x) for x <= 0 (used in LogSumExp).
inline float32x4_t NeonExpNegPs(float32x4_t x) {
  const float32x4_t c_exp_lo = vdupq_n_f32(-87.33654475f);
  const float32x4_t c_zero = vdupq_n_f32(0.0f);
  const float32x4_t c_log2ef = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t c_c1 = vdupq_n_f32(0.693359375f);
  const float32x4_t c_c2 = vdupq_n_f32(-2.12194440e-4f);
  const float32x4_t c_p0 = vdupq_n_f32(1.9875691500E-4f);
  const float32x4_t c_p1 = vdupq_n_f32(1.3981999507E-3f);
  const float32x4_t c_p2 = vdupq_n_f32(8.3334519073E-3f);
  const float32x4_t c_p3 = vdupq_n_f32(4.1665795894E-2f);
  const float32x4_t c_p4 = vdupq_n_f32(1.6666665459E-1f);
  const float32x4_t c_p5 = vdupq_n_f32(5.0000001201E-1f);
  const float32x4_t c_one = vdupq_n_f32(1.0f);

  x = vmaxq_f32(x, c_exp_lo);
  x = vminq_f32(x, c_zero);

#if defined(__aarch64__)
  float32x4_t fx = vrndnq_f32(vmulq_f32(x, c_log2ef));
  int32x4_t emm0 = vcvtq_s32_f32(fx);
#else
  int32x4_t emm0 =
      vcvtq_s32_f32(vsubq_f32(vmulq_f32(x, c_log2ef), vdupq_n_f32(0.5f)));
  float32x4_t fx = vcvtq_f32_s32(emm0);
#endif

  float32x4_t r = vmlsq_f32(x, fx, c_c1);
  r = vmlsq_f32(r, fx, c_c2);

  float32x4_t z = vmulq_f32(r, r);
  float32x4_t y = vmlaq_f32(c_p1, c_p0, r);
  y = vmlaq_f32(c_p2, y, r);
  y = vmlaq_f32(c_p3, y, r);
  y = vmlaq_f32(c_p4, y, r);
  y = vmlaq_f32(c_p5, y, r);
  y = vmlaq_f32(r, y, z);
  y = vaddq_f32(y, c_one);

  int32x4_t pow2n = vshlq_n_s32(vaddq_s32(emm0, vdupq_n_s32(0x7f)), 23);
  return vmulq_f32(y, vreinterpretq_f32_s32(pow2n));
}

}  // namespace detail
#endif  // ARM NEON

inline float FastLogSumExp(const float *input, int32_t len,
                           float inv_temp = 1.0f) {
  if (len <= 0) return -std::numeric_limits<float>::infinity();
  if (inv_temp != 1.0f) {
    float m = input[0] * inv_temp;
    for (int32_t i = 1; i < len; ++i) {
      float v = input[i] * inv_temp;
      if (v > m) m = v;
    }
    double sum = 0.0;
    for (int32_t i = 0; i < len; ++i) {
      sum += std::exp(static_cast<double>(input[i] * inv_temp - m));
    }
    return static_cast<float>(static_cast<double>(m) + std::log(sum));
  }

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  int32_t i = 0;
  float m = input[0];
  if (len >= 16) {
    float32x4_t vm0 = vld1q_f32(input);
    float32x4_t vm1 = vld1q_f32(input + 4);
    float32x4_t vm2 = vld1q_f32(input + 8);
    float32x4_t vm3 = vld1q_f32(input + 12);
    for (i = 16; i + 16 <= len; i += 16) {
      vm0 = vmaxq_f32(vm0, vld1q_f32(input + i));
      vm1 = vmaxq_f32(vm1, vld1q_f32(input + i + 4));
      vm2 = vmaxq_f32(vm2, vld1q_f32(input + i + 8));
      vm3 = vmaxq_f32(vm3, vld1q_f32(input + i + 12));
    }
    vm0 = vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3));
    m = detail::NeonMaxV(vm0);
  }
  for (; i < len; ++i) {
    if (input[i] > m) m = input[i];
  }

  float32x4_t vmax = vdupq_n_f32(m);
  float32x4_t vs0 = vdupq_n_f32(0.0f);
  float32x4_t vs1 = vdupq_n_f32(0.0f);
  float32x4_t vs2 = vdupq_n_f32(0.0f);
  float32x4_t vs3 = vdupq_n_f32(0.0f);
  for (i = 0; i + 16 <= len; i += 16) {
    vs0 = vaddq_f32(vs0, detail::NeonExpNegPs(vsubq_f32(vld1q_f32(input + i), vmax)));
    vs1 = vaddq_f32(vs1, detail::NeonExpNegPs(vsubq_f32(vld1q_f32(input + i + 4), vmax)));
    vs2 = vaddq_f32(vs2, detail::NeonExpNegPs(vsubq_f32(vld1q_f32(input + i + 8), vmax)));
    vs3 = vaddq_f32(vs3, detail::NeonExpNegPs(vsubq_f32(vld1q_f32(input + i + 12), vmax)));
  }
  double sum = static_cast<double>(
      detail::NeonSumV(vaddq_f32(vaddq_f32(vs0, vs1), vaddq_f32(vs2, vs3))));
  for (; i < len; ++i) {
    sum += std::exp(static_cast<double>(input[i] - m));
  }
  return static_cast<float>(static_cast<double>(m) + std::log(sum));
#else
  float m = *std::max_element(input, input + len);
  double sum = 0.0;
  for (int32_t i = 0; i < len; ++i) {
    sum += std::exp(static_cast<double>(input[i] - m));
  }
  return static_cast<float>(static_cast<double>(m) + std::log(sum));
#endif
}

/** Single-row fused LogSumExp (both blank-penalized and unpenalized) + Top-K
 *  for transducer modified beam search (topk <= 16).
 */
inline void RowLogSumExpTopK(const float *row, int32_t vocab_size,
                             float blank_penalty, int32_t topk,
                             float *out_lse_penalized,
                             float *out_lse_unpenalized, float *top_vals,
                             int32_t *top_cols, int32_t *out_count) {
  const int32_t k = std::min<int32_t>(vocab_size, topk);
  *out_count = k;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int32_t c = 0; c < k; ++c) {
    top_vals[c] = neg_inf;
    top_cols[c] = -1;
  }

  auto insert_cand = [&](float val, int32_t col) {
    if (val <= top_vals[k - 1]) return;
    int32_t pos = k - 1;
    while (pos > 0 && val > top_vals[pos - 1]) {
      top_vals[pos] = top_vals[pos - 1];
      top_cols[pos] = top_cols[pos - 1];
      --pos;
    }
    top_vals[pos] = val;
    top_cols[pos] = col;
  };

  const float orig_blank = row[0];
  const float pen_blank =
      (blank_penalty > 0.0f) ? (orig_blank - blank_penalty) : orig_blank;
  insert_cand(pen_blank, 0);
  float row_max = pen_blank;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  float32x4_t vmax = vdupq_n_f32(row_max);
  float32x4_t vthresh = vdupq_n_f32(top_vals[k - 1]);
  int32_t j = 1;
  for (; j + 4 <= vocab_size; j += 4) {
    float32x4_t v = vld1q_f32(row + j);
    vmax = vmaxq_f32(vmax, v);
    uint32x4_t gt = vcgtq_f32(v, vthresh);
    if (__builtin_expect(detail::NeonAnyTrue(gt), 0)) {
      float lanes[4];
      vst1q_f32(lanes, v);
      insert_cand(lanes[0], j);
      insert_cand(lanes[1], j + 1);
      insert_cand(lanes[2], j + 2);
      insert_cand(lanes[3], j + 3);
      vthresh = vdupq_n_f32(top_vals[k - 1]);
    }
  }
  row_max = std::max(row_max, detail::NeonMaxV(vmax));
  for (; j < vocab_size; ++j) {
    float v = row[j];
    if (v > row_max) row_max = v;
    insert_cand(v, j);
  }

  float32x4_t vrmax = vdupq_n_f32(row_max);
  float32x4_t vs0 = vdupq_n_f32(0.0f);
  float32x4_t vs1 = vdupq_n_f32(0.0f);
  float32x4_t vs2 = vdupq_n_f32(0.0f);
  float32x4_t vs3 = vdupq_n_f32(0.0f);
  for (j = 1; j + 16 <= vocab_size; j += 16) {
    vs0 = vaddq_f32(vs0, detail::NeonExpNegPs(vsubq_f32(vld1q_f32(row + j), vrmax)));
    vs1 = vaddq_f32(vs1, detail::NeonExpNegPs(vsubq_f32(vld1q_f32(row + j + 4), vrmax)));
    vs2 = vaddq_f32(vs2, detail::NeonExpNegPs(vsubq_f32(vld1q_f32(row + j + 8), vrmax)));
    vs3 = vaddq_f32(vs3, detail::NeonExpNegPs(vsubq_f32(vld1q_f32(row + j + 12), vrmax)));
  }
  double sum_rest = static_cast<double>(
      detail::NeonSumV(vaddq_f32(vaddq_f32(vs0, vs1), vaddq_f32(vs2, vs3))));
  for (; j < vocab_size; ++j) {
    sum_rest += std::exp(static_cast<double>(row[j] - row_max));
  }
#else
  for (int32_t j = 1; j < vocab_size; ++j) {
    float v = row[j];
    if (v > row_max) row_max = v;
    insert_cand(v, j);
  }
  double sum_rest = 0.0;
  for (int32_t j = 1; j < vocab_size; ++j) {
    sum_rest += std::exp(static_cast<double>(row[j] - row_max));
  }
#endif

  const double rmax_d = static_cast<double>(row_max);
  const double sum_pen =
      sum_rest + std::exp(static_cast<double>(pen_blank) - rmax_d);
  *out_lse_penalized = static_cast<float>(rmax_d + std::log(sum_pen));

  if (blank_penalty == 0.0f) {
    *out_lse_unpenalized = *out_lse_penalized;
  } else {
    const double m_u = std::max(rmax_d, static_cast<double>(orig_blank));
    const double sum_u = sum_rest * std::exp(rmax_d - m_u) +
                         std::exp(static_cast<double>(orig_blank) - m_u);
    *out_lse_unpenalized = static_cast<float>(m_u + std::log(sum_u));
  }
}

inline int32_t ArgMaxWithBlankPenalty(const float *row, int32_t vocab_size,
                                      float blank_penalty) {
  float best_val =
      (blank_penalty > 0.0f) ? (row[0] - blank_penalty) : row[0];
  int32_t best_idx = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  float32x4_t vbest = vdupq_n_f32(best_val);
  int32_t j = 1;
  for (; j + 4 <= vocab_size; j += 4) {
    float32x4_t v = vld1q_f32(row + j);
    uint32x4_t gt = vcgtq_f32(v, vbest);
    if (__builtin_expect(detail::NeonAnyTrue(gt), 0)) {
      float lanes[4];
      vst1q_f32(lanes, v);
      for (int lane = 0; lane < 4; ++lane) {
        if (lanes[lane] > best_val) {
          best_val = lanes[lane];
          best_idx = j + lane;
        }
      }
      vbest = vdupq_n_f32(best_val);
    }
  }
  for (; j < vocab_size; ++j) {
    if (row[j] > best_val) {
      best_val = row[j];
      best_idx = j;
    }
  }
#else
  for (int32_t j = 1; j < vocab_size; ++j) {
    if (row[j] > best_val) {
      best_val = row[j];
      best_idx = j;
    }
  }
#endif
  return best_idx;
}

template <class T>
void LogSoftmax(T *input, int32_t input_len) {
  assert(input);

  T m = *std::max_element(input, input + input_len);

  T sum = 0.0;
  for (int32_t i = 0; i < input_len; i++) {
    sum += exp(input[i] - m);
  }

  T offset = m + log(sum);
  for (int32_t i = 0; i < input_len; i++) {
    input[i] -= offset;
  }
}

template <>
inline void LogSoftmax<float>(float *input, int32_t input_len) {
  assert(input);
  float offset = FastLogSumExp(input, input_len);
  int32_t i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  float32x4_t voff = vdupq_n_f32(offset);
  for (; i + 16 <= input_len; i += 16) {
    vst1q_f32(input + i, vsubq_f32(vld1q_f32(input + i), voff));
    vst1q_f32(input + i + 4, vsubq_f32(vld1q_f32(input + i + 4), voff));
    vst1q_f32(input + i + 8, vsubq_f32(vld1q_f32(input + i + 8), voff));
    vst1q_f32(input + i + 12, vsubq_f32(vld1q_f32(input + i + 12), voff));
  }
#endif
  for (; i < input_len; ++i) {
    input[i] -= offset;
  }
}

template <typename T>
void LogSoftmax(T *in, int32_t w, int32_t h) {
  for (int32_t i = 0; i != h; ++i) {
    LogSoftmax(in, w);
    in += w;
  }
}

template <typename T>
void SubtractBlank(T *in, int32_t w, int32_t h, int32_t blank_idx,
                   float blank_penalty) {
  for (int32_t i = 0; i != h; ++i) {
    in[blank_idx] -= blank_penalty;
    in += w;
  }
}

template <class T>
std::vector<int32_t> TopkIndex(const T *vec, int32_t size, int32_t topk) {
  std::vector<int32_t> vec_index(size);
  std::iota(vec_index.begin(), vec_index.end(), 0);

  int32_t k_num = std::min<int32_t>(size, topk);
  std::partial_sort(vec_index.begin(), vec_index.begin() + k_num,
                    vec_index.end(), [vec](int32_t index_1, int32_t index_2) {
                      return vec[index_1] > vec[index_2];
                    });

  return {vec_index.begin(), vec_index.begin() + k_num};
}

template <class T>
std::vector<int32_t> TopkIndex(const std::vector<std::vector<T>> &vec,
                               int32_t topk) {
  std::vector<T> flatten;
  flatten.reserve(vec.size() * vec[0].size());
  for (const auto &v : vec) {
    flatten.insert(flatten.end(), v.begin(), v.end());
  }

  return TopkIndex(flatten.data(), flatten.size(), topk);
}

}  // namespace sherpa_mnn
#endif  // SHERPA_ONNX_CSRC_MATH_H_
