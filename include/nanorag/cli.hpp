#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

namespace nanorag {

// Deliberately minimal --key value parsing. The guide's rule: if you find
// yourself writing an argument parser for an hour, you have drifted into
// forging stovetops.
class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string tok = argv[i];
            if (tok.rfind("--", 0) != 0) continue;
            std::string key = tok.substr(2);
            const auto eq = key.find('=');
            if (eq != std::string::npos) {
                kv_[key.substr(0, eq)] = key.substr(eq + 1);
            } else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                kv_[key] = argv[++i];
            } else {
                kv_[key] = "1";  // bare flag
            }
        }
    }

    bool has(const std::string& k) const { return kv_.count(k) > 0; }

    std::string get(const std::string& k, const std::string& fallback) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? fallback : it->second;
    }

    // A silently-zero numeric argument is worse than a crash: --sigma abc would
    // collapse every generated vector onto its centroid and make every recall
    // number downstream meaningless, with exit code 0.
    int64_t get_int(const std::string& k, int64_t fallback) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return fallback;
        const char* s = it->second.c_str();
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || *end != '\0' || errno == ERANGE)
            throw std::runtime_error("--" + k + " is not a valid integer: " + it->second);
        return static_cast<int64_t>(v);
    }

    double get_double(const std::string& k, double fallback) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return fallback;
        const char* s = it->second.c_str();
        char* end = nullptr;
        errno = 0;
        const double v = std::strtod(s, &end);
        if (end == s || *end != '\0' || errno == ERANGE)
            throw std::runtime_error("--" + k + " is not a valid number: " + it->second);
        return v;
    }

    std::string require(const std::string& k) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) throw std::runtime_error("missing required argument --" + k);
        return it->second;
    }

private:
    std::map<std::string, std::string> kv_;
};

}  // namespace nanorag
