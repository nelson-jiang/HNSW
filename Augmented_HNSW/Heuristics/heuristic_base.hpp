#pragma once
// -----------------------------------------------------------------------------
// heuristic_base.hpp
//
// Base class for modular HNSW optimization heuristics.
// Each heuristic can be independently chosen and applied by the user.
// -----------------------------------------------------------------------------

#include <vector>
#include <string>
#include <functional>
#include "../HNSW_Core/query_cache.hpp"  // For QueryResultPair

// Forward declaration
class DistanceTracker;

// Result from applying a heuristic
struct HeuristicResult {
    std::vector<int> candidates;           // Remaining candidate neighbors
    std::vector<int> eliminated;           // Eliminated candidates
    std::vector<std::pair<float, int>> evaluated_candidates;  // Candidates with computed distances
    int distance_computations;             // Number of distance computations used
    double elimination_rate;               // Percentage of candidates eliminated
    std::string summary;                   // Human-readable summary
};

// Base class for all heuristics
class HeuristicBase {
public:
    virtual ~HeuristicBase() = default;
    
    // Get the name of this heuristic
    virtual std::string getName() const = 0;
    
    // Get a description of what this heuristic does
    virtual std::string getDescription() const = 0;
    
    // Apply the heuristic to filter/rank candidates
    // Parameters:
    //   query: The new query vector
    //   matching_queries: Cached queries with matching trails
    //   initial_candidates: Initial set of candidate neighbors
    //   k: Number of neighbors to find
    //   distance_func: Function to compute distance between two points
    //   tracker: Tracks distance computations
    virtual HeuristicResult apply(
        const Point& query,
        const std::vector<QueryResultPair>& matching_queries,
        const std::vector<int>& initial_candidates,
        int k,
        std::function<float(const Point&, const Point&)> distance_func,
        DistanceTracker& tracker
    ) = 0;
    
    // Check if this heuristic can be applied given the current state
    virtual bool isApplicable(
        const std::vector<QueryResultPair>& matching_queries,
        const std::vector<int>& candidates
    ) const {
        return !matching_queries.empty() && !candidates.empty();
    }
    
    // Get configuration parameters for this heuristic
    virtual std::vector<std::pair<std::string, std::string>> getParameters() const {
        return {};
    }
};

// Helper class to track distance computations
class DistanceTracker {
public:
    DistanceTracker() : count_(0) {}
    
    // Compute distance and increment counter
    float computeDistance(
        const Point& a, 
        const Point& b,
        std::function<float(const Point&, const Point&)> distance_func
    ) {
        count_++;
        return distance_func(a, b);
    }
    
    // Get current count
    int getCount() const { return count_; }
    
    // Reset counter
    void reset() { count_ = 0; }
    
    // Get count since last checkpoint
    int getCountSince(int checkpoint) const { return count_ - checkpoint; }
    
    // Create checkpoint
    int checkpoint() const { return count_; }
    
private:
    int count_;
}; 