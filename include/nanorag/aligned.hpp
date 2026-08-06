#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <utility>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace nanorag {

// SIMD loads want the base address on a 64-byte boundary: that covers AVX2's
// 32-byte registers and AVX-512's 64-byte ones with one allocation policy.
constexpr std::size_t kAlign = 64;

inline void* aligned_alloc_bytes(std::size_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    // std::aligned_alloc is POSIX/C11 and absent from MinGW and MSVC.
    return _aligned_malloc(bytes, kAlign);
#else
    // std::aligned_alloc additionally requires size to be a multiple of alignment.
    const std::size_t rounded = (bytes + kAlign - 1) & ~(kAlign - 1);
    return std::aligned_alloc(kAlign, rounded);
#endif
}

inline void aligned_free(void* p) noexcept {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// Owning, move-only buffer of T with 64-byte-aligned storage.
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;

    explicit AlignedBuffer(std::size_t count) { allocate(count); }

    ~AlignedBuffer() { aligned_free(ptr_); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            aligned_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void allocate(std::size_t count) {
        aligned_free(ptr_);
        ptr_ = nullptr;
        count_ = 0;
        if (count == 0) return;
        void* raw = aligned_alloc_bytes(count * sizeof(T));
        if (!raw) throw std::bad_alloc();
        ptr_ = static_cast<T*>(raw);
        count_ = count;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0; }

    T& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

    // Requires a live allocation: a null pointer is 0 % 64 == 0, which would
    // otherwise report an empty or moved-from buffer as "aligned".
    bool is_aligned() const noexcept {
        return ptr_ != nullptr && reinterpret_cast<std::uintptr_t>(ptr_) % kAlign == 0;
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

}  // namespace nanorag
