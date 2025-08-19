# HNSW Heuristics Module

This module provides optimization heuristics for the HNSW cache system to improve search performance. Only one heuristic can be active at a time.

## Available Heuristics

### 1. Triangle Inequality Heuristic
Uses the triangle inequality property of metric spaces to eliminate candidates without computing their distances to the query.

**Key Features:**
- Evaluates candidates in order of their lower bounds
- Computes actual distances until budget is exhausted
- Provides evaluated candidates with distances to completion phase
- Particularly effective in high-dimensional spaces

**Usage:**
```cpp
#include "HNSW_Heuristics/triangle_inequality_heuristic.hpp"

auto ti_heuristic = std::make_unique<TriangleInequalityHeuristic>(&index);
```

### 2. Overlap Heuristic
Analyzes candidate frequency across matching queries and evaluates them in order of frequency.

**Key Features:**
- Counts how often each candidate appears in cached results
- Evaluates candidates starting from most frequent
- Computes actual distances until budget is exhausted
- Provides evaluated candidates with distances to completion phase

**Usage:**
```cpp
#include "HNSW_Heuristics/overlap_heuristic.hpp"

auto overlap_heuristic = std::make_unique<OverlapHeuristic>(&index);
```



## Using Heuristics (Only One Active)

```cpp
// Create heuristic manager
HeuristicManager manager;

// Register both heuristics
manager.registerHeuristic("triangle_inequality", 
    std::make_unique<TriangleInequalityHeuristic>(&index));
manager.registerHeuristic("overlap", 
    std::make_unique<OverlapHeuristic>(&index));

// Choose ONE to be active
manager.setActiveHeuristic("triangle_inequality");  // OR "overlap"

// Apply in search
auto result = manager.applyEnabledHeuristics(query, matches, candidates, k, dist_func, tracker);
```



## Integration with Test Framework

Heuristics are integrated into the test configuration system:

```cpp
// Configuration specifies which heuristic to use
TestConfig config;
config.heuristic_type = "triangle_inequality";  // Or "overlap" or "none"
```

See `test_configurations.hpp` for predefined configurations.

## Files in this Module

- `heuristic_base.hpp` - Base interface for all heuristics
- `triangle_inequality_heuristic.hpp/cxx` - Triangle inequality implementation
- `overlap_heuristic.hpp/cxx` - Overlap frequency heuristic
- `heuristic_manager.hpp` - Heuristic management utilities (one active at a time)


