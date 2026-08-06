// Step 2: exact k-NN by full scan.
//
// This is the oracle. It is O(N*d) per query and makes no attempt to be fast,
// because its job is to be provably right. Every approximate index in this
// repo is scored by how often it agrees with this file's answers, so if this
// is wrong, every recall number downstream is wrong in a way nothing else can
// detect.

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "nanorag/cli.hpp"
#include "nanorag/distance.hpp"
#include "nanorag/fvecs.hpp"
#include "nanorag/topk.hpp"
#include "nanorag/vectorset.hpp"

namespace {

std::vector<nanorag::Candidate> search_one(const nanorag::VectorSet& base, const float* q,
                                           int32_t k, nanorag::Metric metric) {
    std::vector<nanorag::Candidate> cands;
    cands.reserve(static_cast<std::size_t>(base.size()));
    const int32_t dp = base.dim_padded();
    for (int64_t i = 0; i < base.size(); ++i)
        cands.push_back({nanorag::score_scalar(q, base.row(i), dp, metric), base.id(i)});
    nanorag::select_top_k(cands, k);
    return cands;
}

// The gate from issue #2: a query taken to be exactly a stored vector must come
// back as that vector, at distance 0 for L2 and at maximal score for IP. It is
// the cheapest possible check that the metric, the layout, and the selection
// ordering all agree with each other.
bool self_query_gate(const nanorag::VectorSet& base, nanorag::Metric metric, int64_t probe) {
    if (base.size() <= probe) {
        std::printf("gate skipped: dataset has only %lld rows\n",
                    static_cast<long long>(base.size()));
        return true;
    }
    const auto top = search_one(base, base.row(probe), 5, metric);
    const int32_t got = top.empty() ? -1 : top[0].id;
    const float dist = top.empty() ? 0.0f : nanorag::score_to_distance(top[0].score, metric);

    const bool id_ok = (got == static_cast<int32_t>(probe));
    const bool dist_ok = (metric == nanorag::Metric::L2) ? (dist <= 1e-6f) : true;

    std::printf("gate: query = x_%lld -> top1 id=%d  %s=%.9g   %s\n",
                static_cast<long long>(probe), got,
                metric == nanorag::Metric::L2 ? "l2sq" : "ip", dist,
                (id_ok && dist_ok) ? "PASS" : "FAIL");
    return id_ok && dist_ok;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const nanorag::Args args(argc, argv);
        const std::string base_path = args.get("data", "data/vectors.fvecs");
        const std::string query_path = args.get("queries", "data/queries.fvecs");
        const std::string gt_path = args.get("out", "data/groundtruth.ivecs");
        const int32_t k = static_cast<int32_t>(args.get_int("k", 10));
        const nanorag::Metric metric = nanorag::parse_metric(args.get("metric", "ip"));

        if (k <= 0) throw std::runtime_error("--k must be positive");

        const nanorag::VectorSet base = nanorag::read_fvecs(base_path);
        const nanorag::VectorSet queries = nanorag::read_fvecs(query_path);
        if (base.dim() != queries.dim())
            throw std::runtime_error("base and query dimensions disagree");
        if (base.size() < k)
            throw std::runtime_error("--k exceeds the number of base vectors");

        std::printf("base    %lld x %d\n", static_cast<long long>(base.size()), base.dim());
        std::printf("queries %lld x %d\n", static_cast<long long>(queries.size()), queries.dim());
        std::printf("metric  %s   k=%d\n\n", nanorag::metric_name(metric), k);

        if (!self_query_gate(base, metric, 5)) return 1;

        std::vector<std::vector<int32_t>> gt;
        gt.reserve(static_cast<std::size_t>(queries.size()));

        const auto t0 = std::chrono::steady_clock::now();
        for (int64_t qi = 0; qi < queries.size(); ++qi) {
            const auto top = search_one(base, queries.row(qi), k, metric);
            std::vector<int32_t> ids;
            ids.reserve(top.size());
            for (const auto& c : top) ids.push_back(c.id);
            gt.push_back(std::move(ids));
        }
        const auto t1 = std::chrono::steady_clock::now();

        const double secs = std::chrono::duration<double>(t1 - t0).count();
        const double per_query_ms = queries.size() ? (secs * 1000.0 / queries.size()) : 0.0;

        nanorag::write_ivecs(gt_path, gt);

        // Comparisons per second, the only honest throughput number for a scan:
        // it is independent of k and of the dataset shape.
        const double comparisons = static_cast<double>(base.size()) * queries.size();
        std::printf("\nscanned %lld queries in %.3f s  (%.3f ms/query, %.1f M comparisons/s)\n",
                    static_cast<long long>(queries.size()), secs, per_query_ms,
                    secs > 0 ? comparisons / secs / 1e6 : 0.0);
        std::printf("wrote %s  (%lld rows x %d ids)\n", gt_path.c_str(),
                    static_cast<long long>(gt.size()), k);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "brute_force: %s\n", e.what());
        return 1;
    }
}
