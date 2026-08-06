// Tests for the exact-search primitives: the scalar kernels, the top-k
// selection ordering, and recall@k itself. These are the pieces the whole
// benchmark rests on, so a bug here would be invisible everywhere else.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "nanorag/distance.hpp"
#include "nanorag/topk.hpp"
#include "nanorag/vectorset.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void test_scalar_kernels() {
    std::printf("scalar dot and squared L2\n");
    nanorag::VectorSet vs(2, 3);
    // a = (1,2,3), b = (4,5,6): dot = 32, l2sq = 9+9+9 = 27
    vs.row(0)[0] = 1; vs.row(0)[1] = 2; vs.row(0)[2] = 3;
    vs.row(1)[0] = 4; vs.row(1)[1] = 5; vs.row(1)[2] = 6;
    const int32_t dp = vs.dim_padded();
    check(std::fabs(nanorag::dot_scalar(vs.row(0), vs.row(1), dp) - 32.0f) < 1e-5f,
          "dot((1,2,3),(4,5,6)) == 32 with d=3 padded to " + std::to_string(dp));
    check(std::fabs(nanorag::l2sq_scalar(vs.row(0), vs.row(1), dp) - 27.0f) < 1e-5f,
          "l2sq((1,2,3),(4,5,6)) == 27, pad contributes nothing");
    check(nanorag::l2sq_scalar(vs.row(0), vs.row(0), dp) == 0.0f, "l2sq(a,a) == 0 exactly");
}

// ||q-x||^2 = ||q||^2 + ||x||^2 - 2(q.x). For unit vectors that collapses to
// 2 - 2(q.x), which is why an inner-product ranking and an L2 ranking agree
// on normalized data. If this ever fails, the two metrics have silently
// diverged and recall comparisons between them become meaningless.
void test_metric_identity() {
    std::printf("the L2 / inner-product identity on normalized vectors\n");
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    nanorag::VectorSet vs(2, 64);
    for (int64_t i = 0; i < 2; ++i)
        for (int32_t j = 0; j < 64; ++j) vs.row(i)[j] = g(rng);
    vs.normalize();

    const int32_t dp = vs.dim_padded();
    const float ip = nanorag::dot_scalar(vs.row(0), vs.row(1), dp);
    const float l2 = nanorag::l2sq_scalar(vs.row(0), vs.row(1), dp);
    check(std::fabs(l2 - (2.0f - 2.0f * ip)) < 1e-4f,
          "||q-x||^2 == 2 - 2(q.x) to 1e-4");

    // And the orderings must actually agree.
    const float s_ip = nanorag::score_scalar(vs.row(0), vs.row(1), dp, nanorag::Metric::InnerProduct);
    const float s_l2 = nanorag::score_scalar(vs.row(0), vs.row(1), dp, nanorag::Metric::L2);
    const float s_ip_self = nanorag::score_scalar(vs.row(0), vs.row(0), dp, nanorag::Metric::InnerProduct);
    const float s_l2_self = nanorag::score_scalar(vs.row(0), vs.row(0), dp, nanorag::Metric::L2);
    check(s_ip_self > s_ip && s_l2_self > s_l2,
          "both metrics rank a vector closest to itself");
}

void test_selection_ordering() {
    std::printf("top-k selection\n");
    std::vector<nanorag::Candidate> c = {{0.1f, 3}, {0.9f, 1}, {0.5f, 7}, {0.9f, 0}, {0.3f, 9}};
    nanorag::select_top_k(c, 3);
    check(c.size() == 3, "returns exactly k");
    check(c[0].id == 0 && c[1].id == 1,
          "score ties broken by ascending id: (0.9,id=0) before (0.9,id=1)");
    check(c[2].id == 7, "third is the next best score");

    // k larger than the candidate pool must not read past the end.
    std::vector<nanorag::Candidate> few = {{1.0f, 4}, {2.0f, 2}};
    nanorag::select_top_k(few, 10);
    check(few.size() == 2 && few[0].id == 2, "k > N returns all, still ordered");

    std::vector<nanorag::Candidate> none;
    nanorag::select_top_k(none, 5);
    check(none.empty(), "empty input stays empty");
}

// The tiebreak has to survive nth_element's arbitrary pivoting, or the
// groundtruth file changes between runs and every recall number jitters.
void test_selection_determinism() {
    std::printf("selection is deterministic under heavy ties\n");
    std::vector<nanorag::Candidate> a, b;
    for (int32_t i = 0; i < 500; ++i) a.push_back({float(i % 3), i});
    b = a;
    std::mt19937 rng(11);
    std::shuffle(b.begin(), b.end(), rng);

    nanorag::select_top_k(a, 20);
    nanorag::select_top_k(b, 20);
    bool same = a.size() == b.size();
    for (std::size_t i = 0; same && i < a.size(); ++i)
        if (a[i].id != b[i].id) same = false;
    check(same, "same result from shuffled input, 500 candidates over 3 distinct scores");
}

void test_recall() {
    std::printf("recall@k\n");
    std::vector<int32_t> truth = {1, 2, 3, 4, 5};
    check(nanorag::recall_at_k({1, 2, 3, 4, 5}, truth, 5) == 1.0, "identical lists -> 1.0");
    check(nanorag::recall_at_k({5, 4, 3, 2, 1}, truth, 5) == 1.0,
          "same set in a different order -> 1.0, it is a set measure");
    check(nanorag::recall_at_k({1, 2, 3, 99, 98}, truth, 5) == 0.6, "3 of 5 -> 0.6");
    check(nanorag::recall_at_k({90, 91, 92, 93, 94}, truth, 5) == 0.0, "disjoint -> 0.0");
    check(nanorag::recall_at_k({1, 2}, truth, 5) == 0.4,
          "a short result is penalized, denominator stays k");
}

void test_metric_parsing() {
    std::printf("metric parsing\n");
    check(nanorag::parse_metric("ip") == nanorag::Metric::InnerProduct, "ip");
    check(nanorag::parse_metric("l2") == nanorag::Metric::L2, "l2");
    bool threw = false;
    try { nanorag::parse_metric("cosine"); } catch (const std::exception&) { threw = true; }
    check(threw, "an unknown metric throws rather than defaulting silently");
}

}  // namespace

int main() {
    test_scalar_kernels();
    test_metric_identity();
    test_selection_ordering();
    test_selection_determinism();
    test_recall();
    test_metric_parsing();

    std::printf("\n%s (%d failing check%s)\n", g_failures == 0 ? "ALL PASS" : "FAILURES",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
