// Regression tests for the layout invariants and for the specific defects
// found reviewing the first cut. Each CHECK names the property, so a failure
// says what broke rather than just which line.

#include <cmath>
#include <cstdio>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "nanorag/aligned.hpp"
#include "nanorag/vectorset.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

// Every row must be 64-byte aligned, not just row 0. This is the property the
// aligned SIMD loads depend on, and it holds because d_padded is a multiple of
// 16 floats, which is exactly one 64-byte cache line.
void test_row_alignment() {
    std::printf("row alignment across dimensions\n");
    for (int32_t d : {1, 7, 8, 15, 16, 17, 100, 128, 129, 384, 768, 960}) {
        nanorag::VectorSet vs(64, d);
        bool all_aligned = true;
        for (int64_t i = 0; i < vs.size(); ++i)
            if (reinterpret_cast<std::uintptr_t>(vs.row(i)) % nanorag::kAlign != 0)
                all_aligned = false;
        check(all_aligned, "d=" + std::to_string(d) + " -> d_padded=" +
                               std::to_string(vs.dim_padded()) + ", all 64 rows aligned");
    }
}

void test_pad_zeroed() {
    std::printf("pad floats read as exact zero\n");
    nanorag::VectorSet vs(4, 100);
    for (int64_t i = 0; i < vs.size(); ++i)
        for (int32_t j = 0; j < vs.dim(); ++j) vs.row(i)[j] = 1.0f;
    bool clean = true;
    for (int64_t i = 0; i < vs.size(); ++i)
        for (int32_t j = vs.dim(); j < vs.dim_padded(); ++j)
            if (vs.row(i)[j] != 0.0f) clean = false;
    check(clean, "d=100 d_padded=112, the 12 pad floats are 0 on every row");
}

// A defaulted move would copy the shape scalars and null only the buffers,
// leaving the source claiming rows it no longer owns.
void test_moved_from_is_empty() {
    std::printf("moved-from VectorSet reports an empty shape\n");
    nanorag::VectorSet a(4, 128);
    nanorag::VectorSet b = std::move(a);
    check(a.size() == 0, "moved-from size() == 0");
    check(a.dim() == 0, "moved-from dim() == 0");
    check(a.dim_padded() == 0, "moved-from dim_padded() == 0");
    check(a.bytes() == 0, "moved-from bytes() == 0");
    check(!a.is_aligned(), "moved-from is_aligned() is false, not vacuously true");
    check(b.size() == 4 && b.dim() == 128, "destination kept the shape");

    nanorag::VectorSet c(2, 32);
    c = std::move(b);
    check(b.size() == 0 && b.dim() == 0, "move-assignment also clears the source");
    check(c.size() == 4 && c.dim() == 128, "move-assignment target took the shape");
}

// resize() allocates into locals and commits only once both succeed, which
// gives the strong exception guarantee: a throwing resize leaves the object
// exactly as it was. The original defect did the opposite, freeing the old
// buffer first and then advertising a shape it never allocated.
void test_failed_resize_preserves_state() {
    std::printf("a throwing resize leaves the object untouched\n");
    nanorag::VectorSet vs(8, 64);
    for (int64_t i = 0; i < vs.size(); ++i)
        for (int32_t j = 0; j < vs.dim(); ++j) vs.row(i)[j] = float(i * 100 + j);

    bool threw = false;
    try {
        vs.resize(int64_t(1) << 40, 768);  // ~3.4 PB, cannot succeed
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "oversized resize throws");
    check(vs.size() == 8 && vs.dim() == 64, "shape is still 8x64, not the requested 1<<40");
    check(vs.bytes() == 8 * 64 * sizeof(float) + 8 * sizeof(int32_t),
          "bytes() reports the real allocation, not a petabyte");
    check(vs.is_aligned(), "the original allocation is still live and aligned");

    bool data_intact = true;
    for (int64_t i = 0; i < vs.size(); ++i)
        for (int32_t j = 0; j < vs.dim(); ++j)
            if (vs.row(i)[j] != float(i * 100 + j)) data_intact = false;
    check(data_intact, "the existing contents survived the failed resize");
}

void test_resize_validation() {
    std::printf("resize rejects bad shapes\n");
    nanorag::VectorSet vs;
    bool neg = false, zero = false;
    try { vs.resize(-1, 8); } catch (const std::invalid_argument&) { neg = true; }
    try { vs.resize(4, 0); } catch (const std::invalid_argument&) { zero = true; }
    check(neg, "negative row count throws");
    check(zero, "zero dimension throws");
}

// 1.0/sqrt(sum) for a subnormal row is about 1e44, which overflows float to
// +inf the instant it is narrowed. NaN must not survive either, since it
// compares false against everything and would corrupt every top-k heap.
void test_normalize_edge_cases() {
    std::printf("normalize survives zero, subnormal, and NaN rows\n");
    const float denorm = std::numeric_limits<float>::denorm_min();

    nanorag::VectorSet vs(4, 128);
    for (int32_t j = 0; j < 128; ++j) {
        vs.row(0)[j] = 0.0f;                                     // zero row
        vs.row(1)[j] = denorm;                                   // all subnormal
        vs.row(2)[j] = 1.0f;                                     // ordinary
        vs.row(3)[j] = (j == 3) ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
    }
    vs.normalize();

    bool zero_ok = true, denorm_ok = true, normal_ok = true, nan_contained = true;
    for (int32_t j = 0; j < 128; ++j) {
        if (vs.row(0)[j] != 0.0f) zero_ok = false;
        if (!std::isfinite(vs.row(1)[j])) denorm_ok = false;
        if (!std::isfinite(vs.row(2)[j])) normal_ok = false;
        if (std::isinf(vs.row(3)[j])) nan_contained = false;
    }
    double n2 = 0.0;
    for (int32_t j = 0; j < 128; ++j) n2 += double(vs.row(2)[j]) * vs.row(2)[j];

    check(zero_ok, "zero row left untouched, no NaN produced");
    check(denorm_ok, "all-subnormal row stays finite instead of going to +inf");
    check(normal_ok && std::fabs(std::sqrt(n2) - 1.0) < 1e-6, "ordinary row normalizes to unit length");
    check(nan_contained, "a NaN component does not become +inf");
}

void test_large_shape_arithmetic() {
    std::printf("shape arithmetic stays 64-bit\n");
    // No allocation: just prove the index math for 10M x 768 does not truncate.
    const int64_t n = 10'000'000;
    const int64_t dp = nanorag::pad_dim(768);
    const int64_t elems = n * dp;
    check(dp == 768, "pad_dim(768) == 768");
    check(elems == 7'680'000'000LL, "N*d_padded == 7.68e9, no 32-bit wrap");
    check(elems * int64_t(sizeof(float)) == 30'720'000'000LL, "byte count == 30.72e9");
}

void test_aligned_buffer_semantics() {
    std::printf("AlignedBuffer move and reallocation semantics\n");
    nanorag::AlignedBuffer<float> a(1024);
    a[0] = 7.0f;
    float* raw = a.data();
    // Through a pointer so the self-move is not diagnosed at compile time;
    // the point is that the runtime guard holds.
    nanorag::AlignedBuffer<float>* alias = &a;
    a = std::move(*alias);  // self-move must not free
    check(a.data() == raw && a[0] == 7.0f, "self-move-assignment preserves the buffer");
    check(a.is_aligned(), "allocation is 64-byte aligned");

    a.allocate(2048);
    check(a.size() == 2048 && a.is_aligned(), "reallocation frees and re-aligns");

    a.allocate(0);
    check(a.data() == nullptr && a.size() == 0, "allocate(0) resets to empty");
    check(!a.is_aligned(), "an empty buffer is not reported as aligned");
}

}  // namespace

int main() {
    test_row_alignment();
    test_pad_zeroed();
    test_moved_from_is_empty();
    test_failed_resize_preserves_state();
    test_resize_validation();
    test_normalize_edge_cases();
    test_large_shape_arithmetic();
    test_aligned_buffer_semantics();

    std::printf("\n%s (%d failing check%s)\n", g_failures == 0 ? "ALL PASS" : "FAILURES",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
