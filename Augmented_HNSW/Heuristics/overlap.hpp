#pragma once
// -----------------------------------------------------------------------------
// overlap_heuristic.hpp
//
// Simple overlap-based heuristic that prioritizes candidates by frequency
// -----------------------------------------------------------------------------

#include "heuristic_base.hpp"
#include "../HNSW_Core/hnsw_cache.hpp"
#include "../HNSW_Core/trail_matcher.hpp"
#include <vector>
#include <unordered_map>
#include <algorithm>

class OverlapHeuristic : public HeuristicBase {
public:
    explicit OverlapHeuristic(HNSWCache* index) : index_(index) {}
    
    // Override from base class - uses budget-aware implementation
    HeuristicResult apply(
        const Point& query,
        const std::vector<QueryResultPair>& matching_queries,
        const std::vector<int>& initial_candidates,
        int k,
        std::function<float(const Point&, const Point&)> distance_func,
        DistanceTracker& tracker
    ) override;
    
    // Budget-aware apply function with distance computations
    HeuristicResult applyWithBudget(
        const Point& query,
        const std::vector<QueryResultPair>& matching_queries,
        const std::vector<int>& initial_candidates,
        int k,
        int budget,  // Distance computation budget
        std::function<float(const Point&, const Point&)> distance_func,
        DistanceTracker& tracker
    );
    
    // Required virtual methods from HeuristicBase
    std::string getName() const override { return "Overlap"; }
    std::string getDescription() const override { 
        return "Prioritizes candidates by frequency in cached queries, evaluates them until budget exhausted"; 
    }
    
private:
    HNSWCache* index_;
}; 