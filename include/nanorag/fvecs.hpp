#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanorag/vectorset.hpp"

namespace nanorag {

// The SIFT/GIST .fvecs and .ivecs formats: each record is a little-endian
// int32 dimension followed by that many float32 (.fvecs) or int32 (.ivecs).
// Every record in a file carries the same dimension, so the count can be
// derived from the file size once the first header is read.
//
// These loaders assume a little-endian host, which every x86 and ARM target
// this project builds for satisfies.

namespace detail {

inline std::FILE* open_or_throw(const std::string& path, const char* mode) {
    std::FILE* f = std::fopen(path.c_str(), mode);
    if (!f) throw std::runtime_error("cannot open file: " + path);
    return f;
}

// std::filesystem::file_size rather than fseek/ftell: ftell returns long,
// which is 32-bit under the LLP64 ABI that MinGW and MSVC use, so it fails
// on any file at or above 2 GiB. GIST1M's base.fvecs is 3.84 GB and the
// study guide's own worked example (1M x 768 floats) is 3.07 GB, so that
// ceiling would have excluded the datasets this engine exists to handle.
inline int64_t file_size_or_throw(const std::string& path) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec) throw std::runtime_error("cannot stat file: " + path + ": " + ec.message());
    return static_cast<int64_t>(sz);
}

// Reads the leading int32 dimension and validates that the file is an exact
// number of whole records. A mismatch means a truncated or wrong-format file,
// which is worth failing loudly on rather than reading as garbage.
inline int32_t read_header_dim(std::FILE* f, int64_t bytes, int32_t elem_size,
                               const std::string& path, int64_t* out_count) {
    if (bytes < 4) throw std::runtime_error("file too small to be a vecs file: " + path);
    int32_t d = 0;
    if (std::fread(&d, sizeof(int32_t), 1, f) != 1)
        throw std::runtime_error("failed reading dimension header: " + path);
    if (d <= 0 || d > (1 << 24)) throw std::runtime_error("implausible dimension in " + path);
    const int64_t record = 4 + static_cast<int64_t>(d) * elem_size;
    if (bytes % record != 0)
        throw std::runtime_error("file size is not a whole number of records: " + path);
    *out_count = bytes / record;
    std::rewind(f);
    return d;
}

// A NaN or infinity in the input silently corrupts everything downstream: NaN
// compares false against every score, so a poisoned row drifts into top-k
// results and displaces genuinely better neighbours without any error surfacing.
// Measured: 207 poisoned rows out of 20,000 put a NaN row into the groundtruth
// of 34% of queries, with the tool exiting 0. Failing at load is the only point
// where the problem is still attributable to the data.
inline void validate_finite(const VectorSet& vs, const std::string& path) {
    for (int64_t i = 0; i < vs.size(); ++i) {
        const float* r = vs.row(i);
        for (int32_t j = 0; j < vs.dim(); ++j) {
            if (!std::isfinite(r[j]))
                throw std::runtime_error("non-finite value at row " + std::to_string(i) +
                                         ", component " + std::to_string(j) + " of " + path);
        }
    }
}

inline void write_all(std::FILE* f, const void* p, std::size_t elem, std::size_t count,
                      const std::string& path) {
    if (std::fwrite(p, elem, count, f) != count)
        throw std::runtime_error("short write to " + path);
}

// fclose is where the last buffered chunk actually reaches disk, so it is both
// the likeliest failure point and the one most often left unchecked. An
// unchecked close turns a full disk into a silently truncated file that only
// resurfaces much later as a confusing "not a whole number of records".
inline void close_or_throw(std::FILE* f, const std::string& path) {
    if (std::fclose(f) != 0) throw std::runtime_error("failed to flush and close " + path);
}

}  // namespace detail

// Loads an .fvecs file into a padded, aligned VectorSet.
inline VectorSet read_fvecs(const std::string& path) {
    const int64_t bytes = detail::file_size_or_throw(path);
    std::FILE* f = detail::open_or_throw(path, "rb");
    try {
        int64_t n = 0;
        const int32_t d = detail::read_header_dim(f, bytes, sizeof(float), path, &n);

        VectorSet vs(n, d);
        for (int64_t i = 0; i < n; ++i) {
            int32_t rec_d = 0;
            if (std::fread(&rec_d, sizeof(int32_t), 1, f) != 1)
                throw std::runtime_error("short read on record header: " + path);
            if (rec_d != d) throw std::runtime_error("ragged dimensions in " + path);
            // Straight into the row: the destination is contiguous for exactly
            // d floats and resize() already zeroed the pad beyond it.
            if (std::fread(vs.row(i), sizeof(float), static_cast<std::size_t>(d), f) !=
                static_cast<std::size_t>(d))
                throw std::runtime_error("short read on record body: " + path);
        }
        std::fclose(f);
        detail::validate_finite(vs, path);
        return vs;
    } catch (...) {
        std::fclose(f);
        throw;
    }
}

inline void write_fvecs(const std::string& path, const VectorSet& vs) {
    std::FILE* f = detail::open_or_throw(path, "wb");
    try {
        const int32_t d = vs.dim();
        for (int64_t i = 0; i < vs.size(); ++i) {
            detail::write_all(f, &d, sizeof(int32_t), 1, path);
            detail::write_all(f, vs.row(i), sizeof(float), static_cast<std::size_t>(d), path);
        }
    } catch (...) {
        std::fclose(f);
        throw;
    }
    detail::close_or_throw(f, path);
}

// .ivecs holds one fixed-width int32 row per record. Used for groundtruth
// top-k id lists, so every row has exactly k entries.
inline std::vector<std::vector<int32_t>> read_ivecs(const std::string& path) {
    const int64_t bytes = detail::file_size_or_throw(path);
    std::FILE* f = detail::open_or_throw(path, "rb");
    try {
        int64_t n = 0;
        const int32_t d = detail::read_header_dim(f, bytes, sizeof(int32_t), path, &n);

        std::vector<std::vector<int32_t>> out(static_cast<std::size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            int32_t rec_d = 0;
            if (std::fread(&rec_d, sizeof(int32_t), 1, f) != 1)
                throw std::runtime_error("short read on record header: " + path);
            if (rec_d != d) throw std::runtime_error("ragged dimensions in " + path);
            auto& row = out[static_cast<std::size_t>(i)];
            row.resize(static_cast<std::size_t>(d));
            if (std::fread(row.data(), sizeof(int32_t), static_cast<std::size_t>(d), f) !=
                static_cast<std::size_t>(d))
                throw std::runtime_error("short read on record body: " + path);
        }
        std::fclose(f);
        return out;
    } catch (...) {
        std::fclose(f);
        throw;
    }
}

inline void write_ivecs(const std::string& path,
                        const std::vector<std::vector<int32_t>>& rows) {
    std::FILE* f = detail::open_or_throw(path, "wb");
    try {
        for (const auto& r : rows) {
            const int32_t d = static_cast<int32_t>(r.size());
            detail::write_all(f, &d, sizeof(int32_t), 1, path);
            detail::write_all(f, r.data(), sizeof(int32_t), r.size(), path);
        }
    } catch (...) {
        std::fclose(f);
        throw;
    }
    detail::close_or_throw(f, path);
}

}  // namespace nanorag
