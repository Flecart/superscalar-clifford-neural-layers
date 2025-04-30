#include <vector>
#ifndef BANCH_MARK_UTILS
#define BANCH_MARK_UTILS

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


void burnin_loop(int runs,std::function<void()> fun,std::vector<long long> & cycles);
void burnin_loop(int runs,std::function<void()> fun){
    for (int run = 0; run < runs; run++) {
        fun();
    }
}

void benchmark(int runs,std::function<void()> fun,std::vector<long long> & cycles);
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
                TIMESTAMP start, cycles = 0;
                for (int run = 0; run < runs; run++) {
                    start = start_vct();
                    fun();
                    cycles[run]=stop_vct(start);
                }
        #else
            kperf_init();
            struct performance_counters startperf, endperf;
            long cycles = 0;
            for (int run = 0; run < runs; run++) {
                startperf = kperf_get_counters();
                fun();
                endperf = kperf_get_counters();
                cycles[run]=endperf.cycles - startperf.cycles;
            }
        #endif
    #endif
}


void fill_vector(float *x, int n) ;
void fill_vector(float *x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = (float)(rand()) / ((float)RAND_MAX);
    }
}

float* create_rand_vector(int total_elements);
float* create_rand_vector(int total_elements){
    float *output = (float *)malloc(total_elements * sizeof(float));
    fill_vector(output, total_elements);
    return output;
}

#endif
