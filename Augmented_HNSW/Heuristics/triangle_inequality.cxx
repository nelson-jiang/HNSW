// -----------------------------------------------------------------------------
// triangle_inequality_heuristic.cxx
//
// Implementation of the Triangle Inequality heuristic for HNSW optimization.
// -----------------------------------------------------------------------------

#include "triangle_inequality_heuristic.hpp"
#include "../HNSW_Core/hnsw_cache.hpp"
#include <unordered_map>
#include <sstream>
#include <iomanip>

// Override from base class - uses budget-aware implementation with large budget
HeuristicResult TriangleInequalityHeuristic::apply(
    const Point& query,
    const std::vector<QueryResultPair>& matching_queries,
    const std::vector<int>& initial_candidates,
    int k,
    std::function<float(const Point&, const Point&)> distance_func,
    DistanceTracker& tracker
) {
    // Pre-compute distances to similar queries
    std::vector<float> query_to_similar_distances;
    query_to_similar_distances.reserve(matching_queries.size());
    
    for (const auto& mq : matching_queries) {
        float dist = tracker.computeDistance(query, mq.query, distance_func);
        query_to_similar_distances.push_back(dist);
    }
    
    // Use a very large budget (effectively unlimited)
    const int large_budget = 1000000;
    
    // Call the budget-aware implementation
    return applyWithBudget(
        query,
        matching_queries,
        query_to_similar_distances,
        initial_candidates,
        k,
        large_budget,
        distance_func,
        tracker
    );
}

// Budget-aware implementation with pre-computed distances
HeuristicResult TriangleInequalityHeuristic::applyWithBudget(
    const Point& query,
    const std::vector<QueryResultPair>& matching_queries,
    const std::vector<float>& query_to_similar_distances,  // Pre-computed distances
    const std::vector<int>& initial_candidates,
    int k,
    int budget,  // Distance computation budget
    std::function<float(const Point&, const Point&)> distance_func,
    DistanceTracker& tracker
) {
    HeuristicResult result;
    int start_count = tracker.checkpoint();
    
    // Step 1: Compute lower bounds for each candidate
    // Using: abs(d(candidate, similar query) - d(similar query, new query))
    struct CandidateLowerBound {
        int id;
        float lower_bound;
        int source_query_idx;
        float cached_distance;  // d(candidate, similar query)
    };
    
    std::vector<CandidateLowerBound> candidate_bounds;
    candidate_bounds.reserve(initial_candidates.size());
    
    for (int candidate : initial_candidates) {
        CandidateLowerBound best_bound;
        best_bound.id = candidate;
        best_bound.lower_bound = 0.0f;
        best_bound.source_query_idx = -1;
        best_bound.cached_distance = 0.0f;
        
        // Check bounds from each matching query
        // If candidate appears in multiple queries' k-NN results,
        // we'll keep the LARGEST (tightest) lower bound
        for (size_t i = 0; i < matching_queries.size(); ++i) {
            const auto& mq = matching_queries[i];
            
            // Find if candidate is in this query's k-NN results
            auto it = std::find(mq.knn_results.begin(), 
                                mq.knn_results.end(), 
                                candidate);
            
            if (it != mq.knn_results.end()) {
                // Get the cached distance d(candidate, similar query)
                size_t idx = std::distance(mq.knn_results.begin(), it);
                float cached_to_candidate = mq.knn_distances[idx];
                
                // Triangle inequality lower bound: 
                // d(query, candidate) >= |d(query, similar) - d(similar, candidate)|
                float lower = std::abs(query_to_similar_distances[i] - cached_to_candidate);
                
                // Keep the tightest (highest) lower bound
                if (lower > best_bound.lower_bound) {
                    best_bound.lower_bound = lower;
                    best_bound.source_query_idx = i;
                    best_bound.cached_distance = cached_to_candidate;
                }
            }
        }
        
        candidate_bounds.push_back(best_bound);
    }
    
    // Step 2: Sort candidates by lower bound (smallest to largest)
    std::sort(candidate_bounds.begin(), candidate_bounds.end(),
              [](const CandidateLowerBound& a, const CandidateLowerBound& b) {
                  return a.lower_bound < b.lower_bound;
              });
    
    // Step 3: Evaluate candidates starting from smallest lower bound
    // Continue until budget is exhausted or all candidates are evaluated
    int current_distance_count = tracker.getCount();
    
    for (const auto& bound : candidate_bounds) {
        // Check if we have budget remaining
        if (current_distance_count >= budget) {
            // Budget exhausted - add remaining as unevaluated candidates
            result.candidates.push_back(bound.id);
        } else {
            // Compute actual distance d(query, candidate)
            float actual_distance = tracker.computeDistance(query, 
                                                           index_->pointGetter(bound.id), 
                                                           distance_func);
            current_distance_count = tracker.getCount();
            
            // Add to evaluated candidates
            result.evaluated_candidates.push_back({actual_distance, bound.id});
        }
    }
    
    // Sort evaluated candidates by actual distance
    std::sort(result.evaluated_candidates.begin(), result.evaluated_candidates.end());
    
    // Calculate statistics
    result.distance_computations = tracker.getCountSince(start_count);
    int evaluated_count = result.evaluated_candidates.size();
    int unevaluated_count = result.candidates.size();
    
    // Create summary
    std::ostringstream summary;
    summary << "Triangle Inequality (Budget-aware): "
            << "Evaluated " << evaluated_count << "/" << initial_candidates.size() << " candidates, "
            << "Budget: " << budget << " (used " << result.distance_computations << "), ";
    
    if (evaluated_count > 0) {
        summary << "Best lower bound: " << std::fixed << std::setprecision(4) 
                << candidate_bounds[0].lower_bound;
        if (unevaluated_count > 0) {
            summary << ", Cutoff at lower bound: " 
                    << candidate_bounds[evaluated_count].lower_bound;
        }
    }
    
    result.summary = summary.str();
    
    return result;
} 