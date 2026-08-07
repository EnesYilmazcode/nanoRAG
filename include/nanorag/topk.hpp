#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nanorag {

struct Candidate {
    double score;  // larger is always better
    int32_t id;
};

// Ordering used everywhere: by score descending, then by id ascending.
//
// The id tiebreak is not cosmetic. Clustered or duplicated vectors produce
// exact score ties constantly, and without a deterministic rule the groundtruth
// file would depend on std::nth_element's internal pivot choices. That would
// make recall@k jitter between runs and make a real regression indistinguishable
// from noise.
//
// NaN is ordered last explicitly. Left to the natural comparisons, a NaN score
// is neither greater nor equal to anything, so it compares "equivalent" to
// every finite score while finite scores stay ordered among themselves. That
// makes the relation non-transitive, which is not a strict weak ordering, which
// makes nth_element and sort undefined behaviour rather than merely wrong.
inline bool better(const Candidate& a, const Candidate& b) {
    const bool a_nan = std::isnan(a.score);
    const bool b_nan = std::isnan(b.score);
    if (a_nan || b_nan) {
        if (a_nan != b_nan) return b_nan;  // any real score beats NaN
        return a.id < b.id;                // both NaN: still deterministic
    }
    if (a.score != b.score) return a.score > b.score;
    return a.id < b.id;
}

// Partial selection: nth_element is O(N) and only guarantees the k-th element
// is in place with everything better ahead of it. Fully sorting all N to read
// off k would be O(N log N) for no benefit, and on a million vectors that
// difference is the whole query budget.
inline void select_top_k(std::vector<Candidate>& cands, int64_t k) {
    if (k <= 0) {
        cands.clear();
        return;
    }
    // Compared as size_t so a candidate list longer than INT32_MAX does not
    // truncate to a negative count and silently return nothing.
    const std::size_t kk = std::min<std::size_t>(static_cast<std::size_t>(k), cands.size());
    if (kk == 0) {
        cands.clear();
        return;
    }
    if (cands.size() > kk) {
        std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(kk),
                         cands.end(), better);
        cands.resize(kk);
    }
    std::sort(cands.begin(), cands.end(), better);
}

// |approx intersect truth| / k, the accuracy axis of every benchmark here.
//
// Genuinely a set measure on both sides. Counting positions instead would let
// an index that returns the same id k times score a perfect 1.0, and repeated
// results are the single most common ANN bug there is: a broken visited-set in
// a graph walk, or a bucket scanned twice in an inverted file. Both would have
// been rewarded rather than caught.
inline double recall_at_k(const std::vector<int32_t>& approx,
                          const std::vector<int32_t>& truth, int64_t k) {
    if (k <= 0) return 0.0;
    const std::size_t kk = static_cast<std::size_t>(k);

    std::vector<int32_t> t(truth.begin(),
                           truth.begin() + static_cast<std::ptrdiff_t>(std::min(kk, truth.size())));
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());

    std::vector<int32_t> a(approx.begin(),
                           approx.begin() + static_cast<std::ptrdiff_t>(std::min(kk, approx.size())));
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());

    std::size_t hits = 0;
    for (int32_t id : a)
        if (std::binary_search(t.begin(), t.end(), id)) ++hits;
    return static_cast<double>(hits) / static_cast<double>(k);
}

}  // namespace nanorag
