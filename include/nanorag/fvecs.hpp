#pragma once

#include <cstdint>
#include <cstdio>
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

inline int64_t file_size(std::FILE* f) {
    if (std::fseek(f, 0, SEEK_END) != 0) throw std::runtime_error("fseek failed");
    const long end = std::ftell(f);
    if (end < 0) throw std::runtime_error("ftell failed");
    std::rewind(f);
    return static_cast<int64_t>(end);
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

}  // namespace detail

// Loads an .fvecs file into a padded, aligned VectorSet.
inline VectorSet read_fvecs(const std::string& path) {
    std::FILE* f = detail::open_or_throw(path, "rb");
    try {
        const int64_t bytes = detail::file_size(f);
        int64_t n = 0;
        const int32_t d = detail::read_header_dim(f, bytes, sizeof(float), path, &n);

        VectorSet vs(n, d);
        std::vector<float> scratch(static_cast<std::size_t>(d));
        for (int64_t i = 0; i < n; ++i) {
            int32_t rec_d = 0;
            if (std::fread(&rec_d, sizeof(int32_t), 1, f) != 1)
                throw std::runtime_error("short read on record header: " + path);
            if (rec_d != d)
                throw std::runtime_error("ragged dimensions in " + path);
            if (std::fread(scratch.data(), sizeof(float), static_cast<std::size_t>(d), f) !=
                static_cast<std::size_t>(d))
                throw std::runtime_error("short read on record body: " + path);
            std::memcpy(vs.row(i), scratch.data(), static_cast<std::size_t>(d) * sizeof(float));
        }
        std::fclose(f);
        return vs;
    } catch (...) {
        std::fclose(f);
        throw;
    }
}

inline void write_fvecs(const std::string& path, const VectorSet& vs) {
    std::FILE* f = detail::open_or_throw(path, "wb");
    const int32_t d = vs.dim();
    for (int64_t i = 0; i < vs.size(); ++i) {
        std::fwrite(&d, sizeof(int32_t), 1, f);
        std::fwrite(vs.row(i), sizeof(float), static_cast<std::size_t>(d), f);
    }
    std::fclose(f);
}

// .ivecs holds one fixed-width int32 row per record. Used for groundtruth
// top-k id lists, so every row has exactly k entries.
inline std::vector<std::vector<int32_t>> read_ivecs(const std::string& path) {
    std::FILE* f = detail::open_or_throw(path, "rb");
    try {
        const int64_t bytes = detail::file_size(f);
        int64_t n = 0;
        const int32_t d = detail::read_header_dim(f, bytes, sizeof(int32_t), path, &n);

        std::vector<std::vector<int32_t>> out(static_cast<std::size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            int32_t rec_d = 0;
            if (std::fread(&rec_d, sizeof(int32_t), 1, f) != 1)
                throw std::runtime_error("short read on record header: " + path);
            if (rec_d != d) throw std::runtime_error("ragged dimensions in " + path);
            out[static_cast<std::size_t>(i)].resize(static_cast<std::size_t>(d));
            if (std::fread(out[static_cast<std::size_t>(i)].data(), sizeof(int32_t),
                           static_cast<std::size_t>(d), f) != static_cast<std::size_t>(d))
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
    for (const auto& r : rows) {
        const int32_t d = static_cast<int32_t>(r.size());
        std::fwrite(&d, sizeof(int32_t), 1, f);
        std::fwrite(r.data(), sizeof(int32_t), r.size(), f);
    }
    std::fclose(f);
}

}  // namespace nanorag
