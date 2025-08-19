#pragma once
// -----------------------------------------------------------------------------
// triangle_inequality_heuristic.hpp
//
// Triangle Inequality heuristic for HNSW optimization.
// Uses the triangle inequality property to eliminate candidates without
// computing their distances to the query.
// -----------------------------------------------------------------------------

#include "heuristic_base.hpp"
#include <algorithm>
#include <limits>

// Forward declaration
class HNSWCache;

class TriangleInequalityHeuristic : public HeuristicBase {
public:
    // Constructor with optional parameters
    explicit TriangleInequalityHeuristic(HNSWCache* index, bool use_tightest_bound = true)
        : index_(index), use_tightest_bound_(use_tightest_bound) {}
    
    std::string getName() const override {
        return "Triangle Inequality";
    }
    
    std::string getDescription() const override {
        return "Uses triangle inequality to establish lower bounds on distances "
               "and evaluates candidates in order of their bounds until budget is exhausted";
    }
    
    // Override from base class - uses budget-aware implementation
    HeuristicResult apply(
        const Point& query,
        const std::vector<QueryResultPair>& matching_queries,
        const std::vector<int>& initial_candidates,
        int k,
        std::function<float(const Point&, const Point&)> distance_func,
        DistanceTracker& tracker
    ) override;
    
    // Budget-aware apply function with pre-computed distances
    HeuristicResult applyWithBudget(
        const Point& query,
        const std::vector<QueryResultPair>& matching_queries,
        const std::vector<float>& query_to_similar_distances,  // Pre-computed distances
        const std::vector<int>& initial_candidates,
        int k,
        int budget,  // Distance computation budget
        std::function<float(const Point&, const Point&)> distance_func,
        DistanceTracker& tracker
    );
    
    std::vector<std::pair<std::string, std::string>> getParameters() const override {
        return {
            {"use_tightest_bound", use_tightest_bound_ ? "true" : "false"}
        };
    }
    
private:
    HNSWCache* index_;  // Pointer to HNSW index for accessing points
    bool use_tightest_bound_;  // Use tightest bound from all matching queries
    
    // Helper struct to store bounds for a candidate
    struct CandidateBound {
        int id;
        float lower_bound;
        float upper_bound;  // For future use
        int source_query_idx;  // Which matching query gave the best bound
    };
}; 