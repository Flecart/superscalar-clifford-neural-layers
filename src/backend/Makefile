# =======================
# Makefile for Clifford Layers C Backend
# =======================
#
# This Makefile is used to compile and run the source code for the Clifford
# Linear project. It handles the building of the project, running of tests,
# and performance tests. The `Makefile` is designed to work with C++ and C
# source files, including handling dependencies.
#
# Available Targets:
# - `make`: Aliased to `make build`.
# - `make build`: Builds all targets (tests and performance scripts).
# - `make test`: Compiles and runs all tests (files starting with `test_`).
# - `make perf`: Compiles and runs all performance tests (files starting with `perf_`).
# - `make clean`: Cleans up the build directory.

# Compiler and flags
CC = g++
CFLAGS = -Wall -g -fsanitize=address
INCLUDES = -Iinclude

# Directories
SRC_DIR = src
TEST_DIR = tests
BUILD_DIR = build

# Sources and headers
SRC_FILES = $(SRC_DIR)/clifford_linear.c $(SRC_DIR)/non_linearities.c
HEADERS = $(wildcard include/*.h)

# Detect all test_*.cpp and perf_*.cpp files
TEST_SCRIPTS = $(wildcard $(TEST_DIR)/test_*.cpp)
PERF_SCRIPTS = $(wildcard $(TEST_DIR)/perf_*.cpp)

# Generate output targets for each test and perf file
# Fixing the pattern to avoid extra 'test_' prefix in target names
TEST_TARGETS = $(patsubst $(TEST_DIR)/test_%.cpp, $(BUILD_DIR)/test_%, $(TEST_SCRIPTS))
PERF_TARGETS = $(patsubst $(TEST_DIR)/perf_%.cpp, $(BUILD_DIR)/perf_%, $(PERF_SCRIPTS))

# Default target
.PHONY: all
all: build $(TEST_TARGETS) $(PERF_TARGETS)

# Just build, no run
.PHONY: build
build:
	mkdir -p $(BUILD_DIR)

# Rule to compile test executables
$(BUILD_DIR)/test_%: $(TEST_DIR)/test_%.cpp $(SRC_FILES) $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $< $(SRC_FILES)

# Rule to compile perf executables
$(BUILD_DIR)/perf_%: $(TEST_DIR)/perf_%.cpp $(SRC_FILES) $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $< $(SRC_FILES)

# Run all test executables
.PHONY: test
test: $(TEST_TARGETS)
	@for test in $^; do \
		echo "Running $$test"; \
		./$$test; \
	done

# Run all perf executables
.PHONY: perf
perf: $(PERF_TARGETS)
	@for perf in $^; do \
		echo "Running $$perf"; \
		./$$perf; \
	done

# Clean everything in build/
.PHONY: clean
clean:
	rm -rf $(BUILD_DIR)/*
