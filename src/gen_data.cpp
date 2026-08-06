// Synthetic dataset generator, so the repo is runnable with zero downloads.
//
// Uniform-random vectors are a bad test set for ANN: in high dimensions every
// point is roughly equidistant from every other, so recall@k measures nothing
// and any index looks equally good. Instead we plant clusters. Base vectors sit
// near a centroid, queries sit near a centroid too, and a query therefore has a
// genuine, findable neighborhood that a graph walk can either reach or miss.

#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "nanorag/cli.hpp"
#include "nanorag/fvecs.hpp"
#include "nanorag/vectorset.hpp"

namespace {

void fill_clustered(nanorag::VectorSet& vs, const std::vector<float>& centroids,
                    int32_t nclusters, float sigma, std::mt19937& rng) {
    const int32_t d = vs.dim();
    std::uniform_int_distribution<int32_t> pick(0, nclusters - 1);
    std::normal_distribution<float> noise(0.0f, sigma);
    for (int64_t i = 0; i < vs.size(); ++i) {
        const int32_t c = pick(rng);
        const float* cen = centroids.data() + static_cast<std::size_t>(c) * d;
        float* r = vs.row(i);
        for (int32_t j = 0; j < d; ++j) r[j] = cen[j] + noise(rng);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const nanorag::Args args(argc, argv);
        const int64_t n = args.get_int("n", 10000);
        const int32_t d = static_cast<int32_t>(args.get_int("d", 128));
        const int64_t nq = args.get_int("nq", 200);
        const int32_t nclusters = static_cast<int32_t>(args.get_int("clusters", 64));
        const float sigma = static_cast<float>(args.get_double("sigma", 0.12));
        const uint32_t seed = static_cast<uint32_t>(args.get_int("seed", 42));
        const std::string out = args.get("out", "data");
        const bool normalize = args.get_int("normalize", 1) != 0;

        if (nclusters <= 0) throw std::runtime_error("--clusters must be positive");
        if (d <= 0) throw std::runtime_error("--d must be positive");
        if (n < 0 || nq < 0) throw std::runtime_error("--n and --nq must be non-negative");

        // git cannot track an empty directory, so data/ does not exist in a
        // fresh clone and the documented first command would fail on it.
        std::error_code ec;
        std::filesystem::create_directories(out, ec);

        std::mt19937 rng(seed);

        // Centroids spread over [-1, 1]^d. Drawn from the same seeded stream, so
        // a given --seed reproduces the whole dataset exactly.
        std::uniform_real_distribution<float> spread(-1.0f, 1.0f);
        std::vector<float> centroids(static_cast<std::size_t>(nclusters) * d);
        for (auto& v : centroids) v = spread(rng);

        nanorag::VectorSet base(n, d);
        fill_clustered(base, centroids, nclusters, sigma, rng);

        // Queries get a slightly wider spread than base vectors so they are not
        // exact duplicates of a stored point, which would make retrieval trivial.
        nanorag::VectorSet queries(nq, d);
        fill_clustered(queries, centroids, nclusters, sigma * 1.5f, rng);

        if (normalize) {
            base.normalize();
            queries.normalize();
        }

        nanorag::write_fvecs(out + "/vectors.fvecs", base);
        nanorag::write_fvecs(out + "/queries.fvecs", queries);

        std::printf("wrote %s/vectors.fvecs  N=%lld d=%d\n", out.c_str(),
                    static_cast<long long>(n), d);
        std::printf("wrote %s/queries.fvecs  N=%lld d=%d\n", out.c_str(),
                    static_cast<long long>(nq), d);
        std::printf("clusters=%d sigma=%.3f seed=%u normalized=%s\n", nclusters, sigma, seed,
                    normalize ? "yes" : "no");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gen_data: %s\n", e.what());
        return 1;
    }
}
