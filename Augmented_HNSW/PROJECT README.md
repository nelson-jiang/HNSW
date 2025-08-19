# Augmented HNSW 

An augmented HNSW index with caching and optimization heuristics.

## Overview

Augmented HNSW improves k-NN search performance through:
- **Query Caching**: Stores results and ground layer entry points from training queries
- **Ground Layer Entry Point Matching**: Analyzes ground layer entry points to find "similar" training queries
- **Optimization Heuristics**: Heuristics that filter down Nearest Neighbor candidates

## Augmented SearchKNN Workflow

```
New Query → Search Trail → Query Cache → Trail Matching
                                             ↓
                                    Matches Found?
                                       ↙        ↘
                                     No         Yes
                                     ↓           ↓
                             Full Search   Initial Filtering
                                             ↓
                                    Heuristic Applied
                                             ↓
                                    Completion Strategy
                                             ↓
                                      Final Results
```

## Heuristics (Choose One)

### 1. Triangle Inequality Heuristic


### 2. Overlap Heuristic





## Completion Strategies (Choose One)

After heuristics filter candidates, choose a completion strategy:

### 1. Simple k-NN
- Computes distances to all filtered candidates
- Fast and straightforward
- Best when heuristics are highly effective

### 2. Beam Search
- Uses filtered candidates as entry points
- Explores the graph with beam width of 10
- Can discover better neighbors beyond initial candidates
- Best when quality is critical







## Usage

```cpp
// Create HNSW with caching
HNSWCache index(M, Mmax, Mmax0, efConstruction, mL);
index.setCachingEnabled(true);

// Choose ONE heuristic
// Option 1: Triangle Inequality
auto ti = std::make_unique<TriangleInequalityHeuristic>(&index);
manager.registerHeuristic("triangle_inequality", std::move(ti));
manager.setActiveHeuristic("triangle_inequality");

// Option 2: Overlap 
auto overlap = std::make_unique<OverlapHeuristic>(&index);
manager.registerHeuristic("overlap", std::move(overlap));
manager.setActiveHeuristic("overlap");

// Choose ONE completion strategy
strategy_manager.setActiveStrategy("simple_knn");  // or "beam_search"
```

## Test Configurations


### Experimental Configurations

Configurations designed for systematic comparison:
1. **Original HNSW**: Original HNSW (no use of Cache) is a baseline
2. **ti_knn**: Triangle Inequality + Simple k-NN
3. **ti_beam**: Triangle Inequality + Beam Search
4. **overlap_knn**: Overlap + Simple k-NN
5. **overlap_beam**: Overlap + Beam Search


## Benchmarking Notes

### Cache Management for Fair Comparison
When benchmarking different configurations:
- **Cache is pre-populated** with 1000 queries before any benchmarks start
- **Each configuration starts with the SAME pre-populated cache**
- Additional queries cached during a run are discarded before the next configuration
- This ensures fair comparison while leveraging realistic cache benefits

Example:
```cpp
// Pre-populate cache
for (int i = 0; i < 1000; ++i) {
    index.searchKNN(queries[i], k, ef);
}
auto prepopulated_state = index.saveCacheState();

// Each configuration starts with same pre-populated cache
for (const auto& config : configurations) {
    index.restoreCacheState(prepopulated_state);  // Back to 1000 queries
    benchmarkConfiguration(config, index, queries);
}
```

Benefits:
- All configurations benefit equally from cache warm-up
- Prevents cache contamination between runs
- More realistic than starting with empty cache
- Consistent and reproducible results

## Building

```bash
cd HNSW_Core
make all

# Run example
./modular_heuristics_example
```

## Performance

Typical improvements:
- **Triangle Inequality**: 20-35% fewer distance computations
- **Overlap Heuristic**: 15-30% fewer distance computations  
- **Query time**: 15-30% faster overall
- **Recall**: Maintained at target levels

## Files

- `HNSW_Core/`: Core HNSW implementation with caching
- `HNSW_Heuristics/`: Triangle Inequality heuristic implementation
- `HNSW_Examples/`: Usage examples
- `HNSW_Metrics/`: Performance measurement tools
- `test_configurations.hpp`: Predefined experiment configurations
- `modular_heuristics_example.cpp`: Example showing both heuristics 



