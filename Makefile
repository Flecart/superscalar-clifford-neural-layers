CXX := g++
CXXFLAGS := -DNO_BINDS -DCOUNT_FLOPS -O3 -std=c++17 -mavx2 -mfma -I src/cliffordlayers-backend/include/ -g
BUILD_DIR := build

# Source files
SRC_CORE := $(shell find src/cliffordlayers-backend/src/core -name '*.cpp')
SRC_PERF := $(filter-out src/cliffordlayers-backend/src/perf/bindings.cpp, \
              $(wildcard src/cliffordlayers-backend/src/perf/*.cpp))
SRCS := $(SRC_CORE) $(SRC_PERF)

# Object files go in build/ with mirrored path structure
OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(SRCS))

# Default target
TARGET := $(BUILD_DIR)/clifford_exec

# Default rule
all: $(TARGET)

# Link target
$(TARGET): $(OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $^

# Compile rule
$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR) callgrind.out.*

profile: $(TARGET)
	valgrind --tool=callgrind --simulate-cache=yes --callgrind-out-file=callgrind.out $(TARGET) $(ARGS)
	kcachegrind callgrind.out
