#include <iostream>
#include <string>
#include <vector>
#include "benchmark_utils.h"

void print_results(const std::string& function_name, const std::string& version, const BenchmarkResults& results) {
    std::cout << "Benchmark Results for Function: " << function_name << ", Version: " << version << "\n";
    std::cout << "------------------------------------------------------------\n";
    std::cout << "Cycles: ";
    for (const auto& cycle : results.cycles) {
        std::cout << cycle << " ";
    }
    std::cout << "\n";

    std::cout << "FLOPs: ";
    for (const auto& flop : results.flop) {
        std::cout << flop << " ";
    }
    std::cout << "\n";

    std::cout << "Bytes: " << results.bytes << "\n";
    std::cout << "------------------------------------------------------------\n\n";
}

int main(int __argc, char* __argv[]) {
    try {
        // Parse command-line arguments
        std::string function_name;
        std::string version;
        int num_runs = 0;

        if (__argc > 1) {
            function_name = __argv[1];
        }
        if (__argc > 2) {
            version = __argv[2];
        }
        if (__argc > 3) {
            num_runs = std::stoi(__argv[3]);
        }

        // List all available functions
        std::vector<std::string> functions = list_functions();
        if (functions.empty()) {
            std::cerr << "No functions available for benchmarking.\n";
            return 1;
        }


        if (function_name.empty()) {
            // If no function name is provided, list all functions
            std::cout << "Available functions:\n";
            for (const auto& func : functions) {
                std::cout << "  " << func << "\n";
            }
            return 0;
        }else if(function_name == "benchmark_all"){
            std::map<std::string, int> benchmark_map = {
                {"clifford_g3_sum_vsilu", 512},
                {"clifford_g3_mean_vsilu", 512},
                {"clifford_g3_linear_vsilu", 32},
                {"clifford_linear_1d_forward", 512},
                {"clifford_linear_2d_forward", 128},
                {"clifford_linear_3d_forward", 32},
                {"clifford_conv_1d_forward", 128},
                {"clifford_conv_2d_forward", 128},
                {"clifford_conv_3d_forward", 8},
                {"clifford_g3_conv_2d_forward", 128},
                {"clifford_g3_conv_2d_trans_forward", 8}
            };
            for(auto [fun,val]:benchmark_map){
                std::vector<std::string> versions = list_function_version(fun);
                for(auto version:versions){
                    benchmark_function(fun, version,val , 5);
                    std::cout <<"DONE:"<<fun<< "  " << version << "\n";
                }
            }
            return 0;
        }
        if (std::find(functions.begin(), functions.end(), function_name) == functions.end()) {
            std::cerr << "Function not found: " << function_name << "\n";
            return 1;
        }

        std::vector<std::string> versions = list_function_version(function_name);
        // List all available versions for the specified function
        if (versions.empty()) {
            std::cerr << "No versions available for function: " << function_name << "\n";
            return 1;
        }

        if (version.empty()) {
            // If no version is provided, list all versions
            std::cout << "Available versions for function " << function_name << ":\n";
            for (const auto& ver : versions) {
                std::cout << "  " << ver << "\n";
            }
            return 0;
        }

        // If num_runs is not provided, set a default value
        if (num_runs <= 0) {
            num_runs = 10; // Default number of runs
        }

        // Define benchmark parameters
        int matrix_size = 8; // Example matrix size
        if (__argc > 4) {
            matrix_size = std::stoi(__argv[4]);
        }
        // Check if the provided version exists
        if(version == "all"){
            for(auto vers:versions){
                benchmark_function(function_name, vers, matrix_size, num_runs);
            }
            return 0;
        } else if (std::find(versions.begin(), versions.end(), version) == versions.end()) {
            std::cerr << "Version not found: " << version << " for function: " << function_name << "\n";
            return 1;
        }

        // Run the benchmark
        BenchmarkResults results = benchmark_function(function_name, version, matrix_size, num_runs);

        // Print the results
        print_results(function_name, version, results);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "An unknown error occurred.\n";
        return 1;
    }

    return 0;
}
