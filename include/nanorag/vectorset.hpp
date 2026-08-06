#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "nanorag/aligned.hpp"

namespace nanorag {

// One AVX-512 register holds 16 floats; one AVX2 register holds 8. Padding the
// row stride to a multiple of 16 means either kernel runs the whole row with no
// scalar remainder loop, at the cost of at most 15 zero floats per vector.
//
// It also buys the property the kernels actually depend on: 16 floats is 64
// bytes, so the row stride is always a whole number of cache lines and EVERY
// row inherits the base allocation's 64-byte alignment, not just row 0. That
// is what makes the aligned load _mm256_load_ps safe on an arbitrary row(i).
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

    VectorSet(const VectorSet&) = delete;
    VectorSet& operator=(const VectorSet&) = delete;

    // The moves are user-declared so the source's shape scalars are cleared
    // along with its buffers. A defaulted move would copy N_/d_/d_padded_ and
    // leave a moved-from object cheerfully reporting rows it no longer owns,
    // which segfaults the first time anything iterates it.
    VectorSet(VectorSet&& o) noexcept
        : data_(std::move(o.data_)),
          ids_(std::move(o.ids_)),
          N_(std::exchange(o.N_, 0)),
          d_(std::exchange(o.d_, 0)),
          d_padded_(std::exchange(o.d_padded_, 0)) {}

    VectorSet& operator=(VectorSet&& o) noexcept {
        if (this != &o) {
            data_ = std::move(o.data_);
            ids_ = std::move(o.ids_);
            N_ = std::exchange(o.N_, 0);
            d_ = std::exchange(o.d_, 0);
            d_padded_ = std::exchange(o.d_padded_, 0);
        }
        return *this;
    }

    // Allocates into locals and commits the shape only once both allocations
    // have succeeded, so a throwing resize leaves the object empty rather than
    // claiming a size it never allocated.
    void resize(int64_t n, int32_t dim) {
        if (n < 0) throw std::invalid_argument("VectorSet: negative row count");
        if (dim <= 0) throw std::invalid_argument("VectorSet: dimension must be positive");

        const int32_t padded = pad_dim(dim);
        AlignedBuffer<float> data;
        AlignedBuffer<int32_t> ids;
        if (n > 0) {
            data.allocate(static_cast<std::size_t>(n) * padded);
            ids.allocate(static_cast<std::size_t>(n));
            std::memset(data.data(), 0, static_cast<std::size_t>(n) * padded * sizeof(float));
            for (int64_t i = 0; i < n; ++i)
                ids[static_cast<std::size_t>(i)] = static_cast<int32_t>(i);
        }

        data_ = std::move(data);
        ids_ = std::move(ids);
        N_ = n;
        d_ = dim;
        d_padded_ = padded;
    }

    const float* row(int64_t i) const { return data_.data() + i * d_padded_; }
    float* row(int64_t i) { return data_.data() + i * d_padded_; }

    int64_t size() const noexcept { return N_; }
    int32_t dim() const noexcept { return d_; }
    int32_t dim_padded() const noexcept { return d_padded_; }
    bool empty() const noexcept { return N_ == 0; }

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
    //
    // The reciprocal stays in double until after the multiply. Computing
    // 1.0/sqrt(sum) for a subnormal row gives roughly 1e44, which overflows
    // float's 3.4e38 range to +inf the moment it is narrowed, poisoning the
    // row. Guarding with !(sum > 0.0) rather than sum <= 0.0 also rejects NaN,
    // which compares false against everything and would otherwise survive into
    // the top-k heaps downstream.
    void normalize() {
        for (int64_t i = 0; i < N_; ++i) {
            float* r = row(i);
            double sum = 0.0;
            for (int32_t j = 0; j < d_; ++j) sum += static_cast<double>(r[j]) * r[j];
            if (!(sum > 0.0)) continue;
            const double inv = 1.0 / std::sqrt(sum);
            for (int32_t j = 0; j < d_; ++j)
                r[j] = static_cast<float>(static_cast<double>(r[j]) * inv);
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
