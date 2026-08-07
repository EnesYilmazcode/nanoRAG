// Step 2: exact k-NN by full scan.
//
// This is the oracle. It is O(N*d) per query and makes no attempt to be fast,
// because its job is to be provably right. Every approximate index in this
// repo is scored by how often it agrees with this file's answers, so if this
// is wrong, every recall number downstream is wrong in a way nothing else can
// detect.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "nanorag/cli.hpp"
#include "nanorag/distance.hpp"
#include "nanorag/fvecs.hpp"
#include "nanorag/topk.hpp"
#include "nanorag/vectorset.hpp"

namespace {

// The candidate buffer is passed in rather than allocated per call: at N=100M
// it is 800 MB, and allocating and freeing that once per query would dominate
// the scan it is supposed to be measuring.
void search_one(const nanorag::VectorSet& base, const float* q, int64_t k,
                nanorag::Metric metric, std::vector<nanorag::Candidate>& scratch) {
    scratch.clear();
    const int32_t dp = base.dim_padded();
    for (int64_t i = 0; i < base.size(); ++i)
        scratch.push_back({nanorag::score_scalar(q, base.row(i), dp, metric), base.id(i)});
    nanorag::select_top_k(scratch, k);
}

double squared_norm(const float* v, int32_t d) {
    double s = 0.0;
    for (int32_t j = 0; j < d; ++j) s += static_cast<double>(v[j]) * v[j];
    return s;
}

// The gate from issue #2: a query taken to be exactly a stored vector must come
// back as the closest thing to itself. It is the cheapest possible check that
// the metric, the layout, and the selection ordering all agree.
//
// Two things it must NOT do, both of which the first version got wrong:
//
//  - It cannot demand top1.id == probe. Real corpora contain exact duplicates
//    (SIFT1M does), and a duplicate at distance 0 legitimately wins the
//    ascending-id tiebreak. The correct invariant is that the probe is TIED at
//    the best score, not that it is the one reported.
//
//  - For inner product the invariant only holds on normalized data. argmax_x
//    <x_p, x> is not x_p in general, because a longer vector in a similar
//    direction scores higher. Since --normalize 0 is a supported option and ip
//    is the default metric, asserting it unconditionally aborts on data the
//    repo's own generator produces.
bool self_query_gate(const nanorag::VectorSet& base, nanorag::Metric metric, int64_t probe,
                     std::vector<nanorag::Candidate>& scratch) {
    if (base.size() <= probe) {
        std::printf("gate skipped: dataset has only %lld rows\n",
                    static_cast<long long>(base.size()));
        return true;
    }
    const int32_t dp = base.dim_padded();
    const float* q = base.row(probe);

    search_one(base, q, 5, metric, scratch);
    if (scratch.empty()) {
        std::printf("gate: FAIL, search returned nothing\n");
        return false;
    }

    const double best = scratch[0].score;
    const double self_score = nanorag::score_scalar(q, base.row(probe), dp, metric);
    const bool tied_at_best = (self_score == best);
    const double dist = nanorag::score_to_distance(best, metric);
    const double nrm2 = squared_norm(q, base.dim());
    const bool normalized = std::fabs(nrm2 - 1.0) < 1e-3;

    std::printf("gate: query = x_%lld -> top1 id=%d  %s=%.9g", static_cast<long long>(probe),
                scratch[0].id, metric == nanorag::Metric::L2 ? "l2sq" : "ip", dist);
    if (scratch[0].id != static_cast<int32_t>(probe) && tied_at_best)
        std::printf("  (tied with x_%lld, duplicate vector)", static_cast<long long>(probe));

    if (metric == nanorag::Metric::InnerProduct && !normalized) {
        // Not an assertable invariant here; say so rather than passing quietly
        // or failing on correct data.
        std::printf("   SKIP (ip on un-normalized data, |x|^2=%.4g)\n", nrm2);
        return true;
    }

    const bool dist_ok = (metric == nanorag::Metric::L2) ? (dist <= 1e-9) : true;
    const bool ok = tied_at_best && dist_ok;
    std::printf("   %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const nanorag::Args args(argc, argv);
        const std::string base_path = args.get("data", "data/vectors.fvecs");
        const std::string query_path = args.get("queries", "data/queries.fvecs");
        const std::string gt_path = args.get("out", "data/groundtruth.ivecs");
        const int64_t k = args.get_int("k", 10);
        const int64_t probe = args.get_int("probe", 5);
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
        std::printf("metric  %s   k=%lld\n\n", nanorag::metric_name(metric),
                    static_cast<long long>(k));

        std::vector<nanorag::Candidate> scratch;
        scratch.reserve(static_cast<std::size_t>(base.size()));

        if (!self_query_gate(base, metric, probe, scratch)) return 1;

        std::vector<std::vector<int32_t>> gt;
        gt.reserve(static_cast<std::size_t>(queries.size()));

        const auto t0 = std::chrono::steady_clock::now();
        for (int64_t qi = 0; qi < queries.size(); ++qi) {
            search_one(base, queries.row(qi), k, metric, scratch);
            std::vector<int32_t> ids;
            ids.reserve(scratch.size());
            for (const auto& c : scratch) ids.push_back(c.id);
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
        std::printf("wrote %s  (%lld rows x %lld ids)\n", gt_path.c_str(),
                    static_cast<long long>(gt.size()), static_cast<long long>(k));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "brute_force: %s\n", e.what());
        return 1;
    }
}
