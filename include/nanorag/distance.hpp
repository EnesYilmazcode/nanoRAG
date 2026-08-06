#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace nanorag {

enum class Metric { InnerProduct, L2 };

inline Metric parse_metric(const std::string& s) {
    if (s == "ip" || s == "dot" || s == "inner_product") return Metric::InnerProduct;
    if (s == "l2" || s == "euclidean") return Metric::L2;
    throw std::runtime_error("unknown metric: " + s + " (expected ip or l2)");
}

inline const char* metric_name(Metric m) {
    return m == Metric::InnerProduct ? "ip" : "l2";
}

// Scalar reference implementations. These are the correctness oracle for the
// SIMD kernels in #3 and are deliberately left unoptimized.
//
// Both loop over d_padded rather than d. The pad is zeroed, so it contributes
// 0 to the dot product and (0-0)^2 = 0 to the squared L2, which means the loop
// bound needs no remainder handling and the SIMD versions can use the exact
// same bound.
inline float dot_scalar(const float* a, const float* b, int32_t d_padded) {
    float acc = 0.0f;
    for (int32_t i = 0; i < d_padded; ++i) acc += a[i] * b[i];
    return acc;
}

inline float l2sq_scalar(const float* a, const float* b, int32_t d_padded) {
    float acc = 0.0f;
    for (int32_t i = 0; i < d_padded; ++i) {
        const float diff = a[i] - b[i];
        acc += diff * diff;
    }
    return acc;
}

// One number where larger always means "closer", so the selection code does not
// have to branch on the metric. For L2 that means negating the squared
// distance; the square root is never taken because it is monotonic and would
// only cost time without changing any ranking.
inline float score_scalar(const float* q, const float* x, int32_t d_padded, Metric m) {
    return m == Metric::InnerProduct ? dot_scalar(q, x, d_padded)
                                     : -l2sq_scalar(q, x, d_padded);
}

// Recovers the reportable distance from an internal score.
inline float score_to_distance(float score, Metric m) {
    return m == Metric::InnerProduct ? score : -score;
}

}  // namespace nanorag
