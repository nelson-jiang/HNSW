# Completion Strategies

## Overview

The completion strategies system provides a modular way to complete k-NN search after heuristics have filtered candidates. Users can choose between different strategies based on their speed/quality requirements.

## Available Strategies

### 1. Simple k-NN Strategy
- **Description**: Computes distances to all filtered candidates and returns k nearest
- **Pros**: Fast, guaranteed to find best among filtered candidates
- **Cons**: Limited to filtered candidates only
- **Best for**: When heuristics are highly effective and speed is critical

### 2. Beam Search Strategy
- **Description**: Uses filtered candidates as entry points and explores the HNSW graph
- **Parameters**:
  - `beam_width`: Number of candidates to keep in beam (default: 10)
  - `max_distance_computations`: Safety limit to prevent runaway searches (default: 500)
- **Pros**: Can discover better neighbors beyond initial candidates
- **Cons**: More distance computations, requires graph access
- **Best for**: When quality is critical and graph has dense regions

## Usage Example

```cpp
// Setup completion manager
CompletionStrategyManager completion_manager;

// Register strategies
completion_manager.registerStrategy(
    "simple_knn",
    std::make_unique<SimpleKNNStrategy>()
);

BeamSearchConfig config;
config.beam_width = 15;
completion_manager.registerStrategy(
    "beam_search",
    std::make_unique<BeamSearchStrategy>(config)
);

// Select strategy
completion_manager.setActiveStrategy("beam_search");

// Complete search after heuristics
DistanceTracker completion_tracker;
CompletionResult result = completion_manager.complete(
    query,
    filtered_candidates,
    k,
    index,
    distance_func,
    completion_tracker
);
```

## Important Note: HNSWCache Modification Required

~~For the Beam Search strategy to work, the `HNSWCache` class needs to expose a method to get neighbors of a node.~~ **UPDATE: The `getNeighbors` method has been implemented in HNSWCache.**

The method provides read-only access to the graph structure needed for beam search exploration:

```cpp
// Get neighbors of a node at a specific layer
std::vector<int> getNeighbors(int node_id, int layer) const {
    if (node_id < 0 || node_id >= static_cast<int>(nodes.size())) {
        return {};
    }
    
    const Node& node = nodes[node_id];
    if (layer < 0 || layer >= static_cast<int>(node.neighbors.size())) {
        return {};
    }
    
    return node.neighbors[layer];
}
```

## Architecture

The system follows the same modular pattern as heuristics:

1. **Base Class** (`CompletionStrategyBase`): Defines interface for all strategies
2. **Concrete Strategies**: Implement specific completion algorithms
3. **Manager** (`CompletionStrategyManager`): Handles registration and execution
4. **Result Structure** (`CompletionResult`): Standardized output format

## Workflow Integration

The completion strategies fit into the overall optimization workflow:

1. New Query → Get Search Trail
2. Trail Matching → Find Similar Queries  
3. Collect Initial Candidates
4. Apply Heuristics → Filter/Rank Candidates
5. **Apply Completion Strategy** → Final k-NN Results

## Distance Computation Tracking

Each phase tracks its distance computations separately:
- Heuristics phase: Tracked in heuristic manager
- Completion phase: Tracked with separate `DistanceTracker` instance
- Total: Sum of both phases

This allows fine-grained analysis of where computations are spent.

## Extending the System

To add a new completion strategy:

1. Create a class inheriting from `CompletionStrategyBase`
2. Implement the required methods:
   - `getName()`: Strategy identifier
   - `getDescription()`: Human-readable description
   - `complete()`: The actual completion algorithm
   - `getParameters()`: Configuration parameters
3. Register with the manager

Example:
```cpp
class MyStrategy : public CompletionStrategyBase {
    // Implementation...
};

completion_manager.registerStrategy(
    "my_strategy",
    std::make_unique<MyStrategy>()
);
``` 