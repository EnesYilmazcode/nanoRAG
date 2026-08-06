#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nanorag {

struct Candidate {
    float score;  // larger is always better
    int32_t id;
};

// Ordering used everywhere: by score descending, then by id ascending.
//
// The id tiebreak is not cosmetic. Clustered or duplicated vectors produce
// exact score ties constantly, and without a deterministic rule the groundtruth
// file would depend on std::nth_element's internal pivot choices. That would
// make recall@k jitter between runs and make a real regression indistinguishable
// from noise.
inline bool better(const Candidate& a, const Candidate& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.id < b.id;
}

// Partial selection: nth_element is O(N) and only guarantees the k-th element
// is in place with everything better ahead of it. Fully sorting all N to read
// off k would be O(N log N) for no benefit, and on a million vectors that
// difference is the whole query budget.
inline void select_top_k(std::vector<Candidate>& cands, int32_t k) {
    const int32_t kk = std::min<int32_t>(k, static_cast<int32_t>(cands.size()));
    if (kk <= 0) {
        cands.clear();
        return;
    }
    if (static_cast<int32_t>(cands.size()) > kk) {
        std::nth_element(cands.begin(), cands.begin() + kk, cands.end(), better);
        cands.resize(static_cast<std::size_t>(kk));
    }
    std::sort(cands.begin(), cands.end(), better);
}

// |approx intersect truth| / k, the accuracy axis of every benchmark here.
// Compares as sets, because a correct neighbor found at a different rank is
// still a correct neighbor.
inline double recall_at_k(const std::vector<int32_t>& approx,
                          const std::vector<int32_t>& truth, int32_t k) {
    if (k <= 0) return 0.0;
    const std::size_t kk = static_cast<std::size_t>(k);
    std::vector<int32_t> t(truth.begin(), truth.begin() + std::min(kk, truth.size()));
    std::sort(t.begin(), t.end());
    int32_t hits = 0;
    const std::size_t limit = std::min(kk, approx.size());
    for (std::size_t i = 0; i < limit; ++i)
        if (std::binary_search(t.begin(), t.end(), approx[i])) ++hits;
    return static_cast<double>(hits) / static_cast<double>(k);
}

}  // namespace nanorag
