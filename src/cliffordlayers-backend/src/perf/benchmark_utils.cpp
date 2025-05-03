#include "benchmark_utils.h"



void burnin_loop(int runs,std::function<void()> fun){
    for (int run = 0; run < runs; run++) {
        fun();
    }
}

void benchmark(int runs,std::function<void()> fun,std::vector<long long>& cycles){
    if (cycles.size() != runs) {
        cycles.resize(runs);
    }
    #ifdef __x86_64__
        myInt64 start = 0;
        for (int run = 0; run < runs; run++) {
            start = start_tsc();
            fun();
            cycles[run]=stop_tsc(start);
        }
    #endif
    #ifdef __aarch64__
        #ifdef PMU
        kperf_init();
        struct performance_counters startperf, endperf;
        long cycles = 0;
        for (int run = 0; run < runs; run++) {
            startperf = kperf_get_counters();
            fun();
            endperf = kperf_get_counters();
            cycles[run]=endperf.cycles - startperf.cycles;
        }
        #else
        TIMESTAMP start, cycles = 0;
        for (int run = 0; run < runs; run++) {
            start = start_vct();
            fun();
            cycles[run]=stop_vct(start);
        }
        #endif
    #endif
}

template <typename T>
std::vector<std::string> keys(const std::map<std::string, T>& m) {
    std::vector<std::string> v;
    v.reserve(m.size());
    for (const auto& [key, _] : m) {
        v.push_back(key);
    }
    return v;
}
