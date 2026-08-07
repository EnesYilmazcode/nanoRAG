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
// The accumulator is double, and that is not fussiness. A float accumulator
// over 768 terms is good to roughly 5e-7 absolute, while the score gaps
// between adjacent top-10 neighbours at that dimension run 1e-7 to 4e-7. The
// error is larger than the gaps, so it inverts them: measured on 1000 queries
// at d=768, a float oracle got the top-100 order wrong on 59.9% of queries and
// the top-10 order wrong on 1.1%. Since every recall number in this project is
// defined as agreement with this file, that error would have been invisible
// and would have made every later measurement quietly wrong.
//
// Returning double matters as much as accumulating in it. Narrowing the result
// back to float recreates ties that the id tiebreak then resolves arbitrarily,
// which recovers only about 90% of the lost orderings.
//
// The cost is 5% on a run-once oracle.
//
// Both loops run to d_padded rather than d. The pad is zeroed, so it adds 0 to
// the dot product and (0-0)^2 to the squared L2, which removes the remainder
// loop and lets the SIMD kernels reuse the identical bound.
inline double dot_scalar(const float* a, const float* b, int32_t d_padded) {
    double acc = 0.0;
    for (int32_t i = 0; i < d_padded; ++i)
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return acc;
}

inline double l2sq_scalar(const float* a, const float* b, int32_t d_padded) {
    double acc = 0.0;
    for (int32_t i = 0; i < d_padded; ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        acc += diff * diff;
    }
    return acc;
}

// One number where larger always means "closer", so the selection code does not
// have to branch on the metric. For L2 that means negating the squared
// distance; the square root is never taken because it is monotonic and would
// only cost time without changing any ranking.
inline double score_scalar(const float* q, const float* x, int32_t d_padded, Metric m) {
    return m == Metric::InnerProduct ? dot_scalar(q, x, d_padded)
                                     : -l2sq_scalar(q, x, d_padded);
}

// Recovers the reportable distance from an internal score.
inline double score_to_distance(double score, Metric m) {
    return m == Metric::InnerProduct ? score : -score;
}

}  // namespace nanorag
