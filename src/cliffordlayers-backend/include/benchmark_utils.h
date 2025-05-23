#ifndef BENCHMARK_UTILS_H
#define BENCHMARK_UTILS_H

#include <functional>
#include <map>
#include <string>
#include <vector>

#ifdef __x86_64__
#ifdef COUNT_FLOPS
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <inttypes.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#endif
#include "tsc.h"
#endif
#ifdef __aarch64__
#ifdef PMU
#include "kperf.h"
#else
#include "vct_arm.h"
#endif
#endif

typedef struct BenchmarkResults
{
   std::vector<long long> cycles;
   std::vector<long long> flop;
   long long bytes;
} BenchmarkResults;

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

BenchmarkResults benchmark(int runs, std::function<void()> fun);

std::vector<std::string> list_functions() ;
std::vector<std::string> list_function_version(std::string function) ;
BenchmarkResults benchmark_function(const std::string& function_name,
                                          const std::string& version, int matrix_size,
                                          int num_runs) ;

#endif /* BENCHMARK_UTILS_H */
