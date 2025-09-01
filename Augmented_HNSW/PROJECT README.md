# Augmented HNSW 

   An augmented HNSW index with caching and optimization heuristics.

## Overview

Augmented HNSW improves k-NN search performance through:
  - **Cache Construction**: Stores results and ground layer entry points (GLEP) from training points
  - **Ground Layer Entry Point (GLEP) Matching**: For each new query, look into Cache to find matching ground layer entry points to obtain "similar" training points
  - **Optimization Heuristics**: Two layers of heuristics that filter down Nearest Neighbor candidates

## Augmented SearchKNN Workflow

```
New Query → Find GLEP → Query Cache → GLEP Matching
                                             ↓
                                    More than max_threshold matches Found?
                                       ↙        ↘
                                     No         Yes
                                     ↓           ↓
                             Ordinary Search   Prepooling (Sample up to max_matches and select the nearest closest_matches matches)
                                             ↓
                                    Heuristic Applied
                                             ↓
                                    Completion Strategy
                                             ↓
                                    Final kNN Results for New Query
```

## Heuristics (Choose One)

    1. Triangle Inequality Heuristic
    2. Overlap Heuristic

## Completion Strategies (Choose One)

    1. Simple k-NN
    2. Beam Search

======================================================================================================================================


## Usage of This Project

   1. Construct an HNSW index
      - Access buildSaveIndex.cxx
      - Edit the Parameters to your choosing (lines 53-57)
      - Compile using the command "g++ -std=c++17 -O3 -o buildSaveIndex buildSaveIndex.cxx baseHNSW.cxx"
      - Run using the command "./buildSaveIndex" 
      - Index will be saved to a file named "hnswIndex_gist1M.hnsw"

   2. Construct a Cache using Training Points
      - Access buildSaveCache.cxx
      - Edit the Parameter "k" to your choosing (line 67)

      - Compile using the command "g++ -std=c++17 -O3 -o buildSaveCache \
      buildSaveCache.cxx \
      Augmented_HNSW/Core/augmentedHNSW.cxx \
      Augmented_HNSW/Tracker/tracker.cxx \
      Augmented_HNSW/Completion/beam_search.cxx \
      Augmented_HNSW/Completion/simple_knn.cxx \
      Augmented_HNSW/Heuristics/overlap.cxx \
      Augmented_HNSW/Heuristics/triangle_inequality.cxx \
      baseHNSW.cxx"

      - Run using the command "./buildSaveCache"
      - Cache will be saved to a file named "cache_gist1M.cache"


   3. Run the benchmarking
      - Access benchmarking.cxx
      - Edit the Parameters "k_to_use" (line 192) and the trailing four parameters on line 197 to your choosing
          - the trailing four parameters are ef, match_threshold, max_matches, closest_matches

      - Compile using the command "g++ -std=c++17 -O3 -o benchmarking benchmarking.cxx Augmented_HNSW/Core/augmentedHNSW.cxx baseHNSW.cxx Augmented_HNSW/Tracker/tracker.cxx Augmented_HNSW/Heuristics/overlap.cxx Augmented_HNSW/Heuristics/triangle_inequality.cxx Augmented_HNSW/Completion/simple_knn.cxx Augmented_HNSW/Completion/beam_search.cxx"

      - Run using the command "./benchmarking"
      - Results will be printed to the console

      - OPTIONAL TO DO:
         - Create a visual of the results
         
         - Access benchmarking.cxx
         - fill in the code on line 223 to store data file to results_path
         - fill in the code starting on line 269 to create a graph of the results

         - Everytime you want to "tweak any knobs",
            - create a new folder within HNSW/Augmented_HNSW/Benchmarks/Benchmarking GIST1M named 2Results, 3Results etc...
            - change results_path to the name of the newly created folder





