# Makefile for GIST1M Two-Configuration Benchmark

CXX = g++
CXXFLAGS = -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra -I../../ -I../../../
LDFLAGS = -fopenmp

# Source files
HNSW_CORE_SRC = ../../HNSW_Core/hnsw_cache.cxx \
                ../../HNSW_Core/trail_matcher.cxx

HEURISTIC_SRC = ../../HNSW_Heuristics/triangle_inequality_heuristic.cxx \
                ../../HNSW_Heuristics/overlap_heuristic.cxx

COMPLETION_SRC = ../../HNSW\ Completion\ Phase/simple_knn_strategy.cxx \
                 ../../HNSW\ Completion\ Phase/beam_search_strategy.cxx

ALL_SRC = $(HNSW_CORE_SRC) $(HEURISTIC_SRC) $(COMPLETION_SRC)

# Target
TARGET = benchmark_gist1m_two_configs

all: $(TARGET)

$(TARGET): benchmark_gist1m_two_configs.cpp $(ALL_SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(TARGET)
	rm -rf two_config_results/

run: $(TARGET)
	./$(TARGET)

.PHONY: all clean run 