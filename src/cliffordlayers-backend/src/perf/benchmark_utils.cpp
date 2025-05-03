#include "benchmark_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <stdint.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>
#include <asm/unistd.h>
#include <sched.h>


void burnin_loop(int runs,std::function<void()> fun){
    for (int run = 0; run < runs; run++) {
        fun();
    }
}

static int perf_event_open(struct perf_event_attr *attr,
                           pid_t pid, int cpu, int group_fd,
                           unsigned long flags)
{
    return syscall(__NR_perf_event_open, attr, pid, cpu, group_fd, flags);
}

// void full_benchmark(int runs,std::function<void()> fun){
// 	cpu_set_t mask;
// 	int cpu = 0;
// 	CPU_ZERO(&mask);
// 	CPU_SET(cpu, &mask);
// 	if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
//     	return
// 	}

//     struct perf_event_attr pe;
//     memset(&pe, 0, sizeof(pe));
//     pe.type           = PERF_TYPE_RAW;   // raw hardware event
//     pe.size           = sizeof(pe);
//     pe.disabled       = 1;               // start disabled
//     pe.exclude_kernel = 1;               // don't count kernel
//     pe.exclude_hv     = 1;               // don't count hypervisor

//     // Open SCALAR_DOUBLE counter (group leader)
//     pe.config = (0x01 << 8) | 0xC7;      // umask=0x01, event=0xC7
//     int fd_sd = perf_event_open(&pe, 0 /*self*/, 0, -1, 0);
//     if (fd_sd < 0) {
//         return
//     }

//         // Open SCALAR_SINGLE in same group
//         pe.config = (0x02 << 8) | 0xC7;      // umask=0x02, event=0xC7
//         int fd_ss = perf_event_open(&pe, 0, 0, fd_sd, 0);
//         if (fd_ss < 0) {
//             perror("perf_event_open SCALAR_SINGLE");
//             close(fd_sd);
//             return EXIT_FAILURE;
//         }

//         // Reset & enable the group
//         ioctl(fd_sd, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
//         ioctl(fd_sd, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);

//         // ---- Begin measured workload ----
//         double a = 0.0;
//         for (long i = 0; i < n; i++) {
//             a += 0.1;
//         }
//         // Prevent the compiler from optimizing away the loop
//         volatile double sink = a;
//         (void)sink;
//         // ---- End measured workload ----

//         // Disable & read
//         ioctl(fd_sd, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
//         uint64_t count_sd = 0, count_ss = 0;
//         if (read(fd_sd, &count_sd, sizeof(count_sd)) < 0) {
//             perror("read SCALAR_DOUBLE");
//         }
//         if (read(fd_ss, &count_ss, sizeof(count_ss)) < 0) {
//             perror("read SCALAR_SINGLE");
//         }

//         printf("Iterations: %ld\n", n);
//         printf("fp_arith_inst_retired.scalar_double = %llu\n",
//                (unsigned long long)count_sd);
//         printf("fp_arith_inst_retired.scalar_single = %llu\n",
//                (unsigned long long)count_ss);

//         close(fd_sd);
//         close(fd_ss);
//         return EXIT_SUCCESS;
//     }

// }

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
