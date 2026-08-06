// The step-1 gate: load a .fvecs file into the flat aligned layout and print
// enough of it that the shape and the alignment can be eyeballed.

#include <cstdio>
#include <string>

#include "nanorag/cli.hpp"
#include "nanorag/fvecs.hpp"

int main(int argc, char** argv) {
    try {
        const nanorag::Args args(argc, argv);
        const std::string path = args.get("data", "data/vectors.fvecs");
        const int32_t preview = static_cast<int32_t>(args.get_int("preview", 5));

        const nanorag::VectorSet vs = nanorag::read_fvecs(path);

        std::printf("file        %s\n", path.c_str());
        std::printf("N           %lld\n", static_cast<long long>(vs.size()));
        std::printf("d           %d\n", vs.dim());
        std::printf("d_padded    %d  (%d pad floats/row)\n", vs.dim_padded(),
                    vs.dim_padded() - vs.dim());
        std::printf("bytes       %.2f MB\n", vs.bytes() / (1024.0 * 1024.0));
        std::printf("aligned64   %s\n", vs.is_aligned() ? "yes" : "NO");

        if (vs.size() > 0) {
            const int32_t show = preview < vs.dim() ? preview : vs.dim();
            std::printf("row 0[0:%d] ", show);
            for (int32_t j = 0; j < show; ++j) std::printf("%9.6f ", vs.row(0)[j]);
            std::printf("\n");

            // The pad must read as exactly zero or every later kernel silently
            // adds garbage to each dot product.
            bool pad_clean = true;
            for (int32_t j = vs.dim(); j < vs.dim_padded(); ++j) {
                if (vs.row(0)[j] != 0.0f) pad_clean = false;
            }
            std::printf("pad zeroed  %s\n", pad_clean ? "yes" : "NO");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "info: %s\n", e.what());
        return 1;
    }
}
