#ifndef BENCHMARK_UTILS_H
#define BENCHMARK_UTILS_H

#ifdef __x86_64__
#include "tsc.h"
#endif
#ifdef __aarch64__
#ifdef PMU
#include "kperf.h"
#else
#include "vct_arm.h"
#endif
#endif

#include <functional>
#include <map>
#include <string>
#include <vector>

template <typename T>
std::vector<std::string> keys(const std::map<std::string, T>& m) {
    std::vector<std::string> v;
    v.reserve(m.size());
    for (const auto& [key, _] : m) {
        v.push_back(key);
    }
    return v;
}

void burnin_loop(int runs, std::function<void()> fun, std::vector<long long>& cycles);

void benchmark(int runs, std::function<void()> fun, std::vector<long long>& cycles);
#endif /* BENCHMARK_UTILS_H */
