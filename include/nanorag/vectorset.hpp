#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "nanorag/aligned.hpp"

namespace nanorag {

// One AVX-512 register holds 16 floats; one AVX2 register holds 8. Padding the
// row stride to a multiple of 16 means either kernel runs the whole row with no
// scalar remainder loop, at the cost of at most 15 zero floats per vector.
constexpr int32_t kLaneFloats = 16;

inline int32_t pad_dim(int32_t d) {
    return ((d + kLaneFloats - 1) / kLaneFloats) * kLaneFloats;
}

// N vectors of logical dimension d, stored row-major in one contiguous block.
// Row i occupies [i*d_padded, i*d_padded + d) with the tail zeroed, so the pad
// contributes exactly 0 to a dot product and exactly 0 to a squared L2 term.
//
// The ids live in a separate parallel array on purpose: the scan loop only
// touches floats, and interleaving a 4-byte id into each row would pollute
// every cache line and break the SIMD stride.
class VectorSet {
public:
    VectorSet() = default;

    VectorSet(int64_t n, int32_t dim) { resize(n, dim); }

    void resize(int64_t n, int32_t dim) {
        if (n < 0 || dim <= 0) throw std::invalid_argument("VectorSet: bad shape");
        N_ = n;
        d_ = dim;
        d_padded_ = pad_dim(dim);
        data_.allocate(static_cast<std::size_t>(n) * d_padded_);
        ids_.allocate(static_cast<std::size_t>(n));
        if (n > 0) {
            std::memset(data_.data(), 0, static_cast<std::size_t>(n) * d_padded_ * sizeof(float));
            for (int64_t i = 0; i < n; ++i) ids_[static_cast<std::size_t>(i)] = static_cast<int32_t>(i);
        }
    }

    const float* row(int64_t i) const { return data_.data() + i * d_padded_; }
    float* row(int64_t i) { return data_.data() + i * d_padded_; }

    int64_t size() const noexcept { return N_; }
    int32_t dim() const noexcept { return d_; }
    int32_t dim_padded() const noexcept { return d_padded_; }

    const int32_t* ids() const noexcept { return ids_.data(); }
    int32_t* ids() noexcept { return ids_.data(); }
    int32_t id(int64_t i) const noexcept { return ids_[static_cast<std::size_t>(i)]; }

    bool is_aligned() const noexcept { return data_.is_aligned(); }

    std::size_t bytes() const noexcept {
        return static_cast<std::size_t>(N_) * d_padded_ * sizeof(float) +
               static_cast<std::size_t>(N_) * sizeof(int32_t);
    }

    // Scale every row to unit L2 length. After this, a dot product IS cosine
    // similarity, which removes a per-query division from the hot loop.
    // A zero row is left alone rather than producing NaN.
    void normalize() {
        for (int64_t i = 0; i < N_; ++i) {
            float* r = row(i);
            double sum = 0.0;
            for (int32_t j = 0; j < d_; ++j) sum += static_cast<double>(r[j]) * r[j];
            if (sum <= 0.0) continue;
            const float inv = static_cast<float>(1.0 / std::sqrt(sum));
            for (int32_t j = 0; j < d_; ++j) r[j] *= inv;
        }
    }

private:
    AlignedBuffer<float> data_;
    AlignedBuffer<int32_t> ids_;
    int64_t N_ = 0;
    int32_t d_ = 0;
    int32_t d_padded_ = 0;
};

}  // namespace nanorag
