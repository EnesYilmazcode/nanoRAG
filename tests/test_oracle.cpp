// Tests for the exact-search primitives: the scalar kernels, the top-k
// selection ordering, and recall@k itself. These are the pieces the whole
// benchmark rests on, so a bug here would be invisible everywhere else.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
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

// Duplicate results are the most common ANN bug there is: a broken visited-set
// in a graph walk, or an inverted-file bucket scanned twice. A position-counting
// recall hands exactly that index a perfect score.
void test_recall_rejects_duplicates() {
    std::printf("recall@k counts distinct ids, not positions\n");
    std::vector<int32_t> truth = {1, 2, 3, 4, 5};
    check(nanorag::recall_at_k({1, 1, 1, 1, 1}, truth, 5) == 0.2,
          "the same correct id five times -> 0.2, not 1.0");
    check(nanorag::recall_at_k({1, 2, 2, 2, 2}, truth, 5) == 0.4,
          "two distinct correct ids -> 0.4");
    check(nanorag::recall_at_k({9, 9, 9, 9, 9}, truth, 5) == 0.0,
          "repeated wrong id -> 0.0");
}

// recall must be bounded by 1.0 even when a caller passes more than k entries,
// and must not read past k on either side.
void test_recall_bounds() {
    std::printf("recall@k truncates both inputs to k\n");
    std::vector<int32_t> truth = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    check(nanorag::recall_at_k({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, truth, 5) == 1.0,
          "10 approx entries scored at k=5 caps at 1.0, never exceeds it");
    check(nanorag::recall_at_k({6, 7, 8, 9, 10}, truth, 5) == 0.0,
          "truth is truncated to its first k, so ids 6-10 do not count");
    check(nanorag::recall_at_k({1, 2, 3}, truth, 0) == 0.0, "k=0 -> 0.0");
    check(nanorag::recall_at_k({1, 2, 3}, truth, -1) == 0.0, "negative k -> 0.0");
    check(nanorag::recall_at_k({}, truth, 5) == 0.0, "empty approx -> 0.0");
}

// The only code path that produces the user-visible distance number, and the
// self-query gate cannot cover it because a self-distance of 0 passes either way.
void test_score_to_distance() {
    std::printf("score to reportable distance\n");
    check(nanorag::score_to_distance(0.75, nanorag::Metric::InnerProduct) == 0.75,
          "ip: the score is already the similarity");
    check(nanorag::score_to_distance(-9.0, nanorag::Metric::L2) == 9.0,
          "l2: the negation is undone, -9 -> 9");
    check(nanorag::score_to_distance(-0.0, nanorag::Metric::L2) == 0.0,
          "l2: a self-query's -0.0 reports as 0");
}

// A NaN score makes the natural comparisons non-transitive, which turns
// nth_element and sort into undefined behaviour rather than merely wrong.
void test_nan_ordering() {
    std::printf("NaN scores are ordered last and keep a strict weak ordering\n");
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    nanorag::Candidate real{0.5, 1};
    nanorag::Candidate bad{nan_v, 2};
    check(nanorag::better(real, bad), "a real score beats NaN");
    check(!nanorag::better(bad, real), "and the reverse is false, so it is antisymmetric");

    nanorag::Candidate bad2{nan_v, 7};
    check(nanorag::better(bad, bad2) && !nanorag::better(bad2, bad),
          "two NaNs still order deterministically by id");

    std::vector<nanorag::Candidate> c = {{nan_v, 0}, {0.1, 1}, {nan_v, 2}, {0.9, 3}};
    nanorag::select_top_k(c, 3);
    check(c.size() == 3 && c[0].id == 3 && c[1].id == 1,
          "selection puts the real scores first and does not crash on NaN");
}

void test_large_k_no_truncation() {
    std::printf("select_top_k with a k beyond int32 range\n");
    std::vector<nanorag::Candidate> c = {{1.0, 0}, {2.0, 1}, {3.0, 2}};
    nanorag::select_top_k(c, int64_t(1) << 33);  // would truncate to a negative int32
    check(c.size() == 3 && c[0].id == 2,
          "a huge k returns everything rather than silently returning none");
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
    test_recall_rejects_duplicates();
    test_recall_bounds();
    test_score_to_distance();
    test_nan_ordering();
    test_large_k_no_truncation();
    test_metric_parsing();

    std::printf("\n%s (%d failing check%s)\n", g_failures == 0 ? "ALL PASS" : "FAILURES",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
