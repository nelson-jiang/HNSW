// -----------------------------------------------------------------------------
// overlap_heuristic.cxx
//
// Simple overlap-based heuristic implementation
// -----------------------------------------------------------------------------

#include "overlap_heuristic.hpp"
#include "../HNSW_Core/hnsw_cache.hpp"
#include <unordered_map>
#include <algorithm>
#include <vector>
#include <sstream>
#include <iomanip>

// Override from base class - uses budget-aware implementation with large budget
HeuristicResult OverlapHeuristic::apply(
    const Point& query,
    const std::vector<QueryResultPair>& matching_queries,
    const std::vector<int>& initial_candidates,
    int k,
    std::function<float(const Point&, const Point&)> distance_func,
    DistanceTracker& tracker
) {
    // Use a large budget (essentially unlimited)
    int large_budget = 1000000;
    return applyWithBudget(query, matching_queries, initial_candidates, k, large_budget, distance_func, tracker);
}

HeuristicResult OverlapHeuristic::applyWithBudget(
    const Point& query,
    const std::vector<QueryResultPair>& matching_queries,
    const std::vector<int>& initial_candidates,
    int k,
    int budget,  // Distance computation budget
    std::function<float(const Point&, const Point&)> distance_func,
    DistanceTracker& tracker
) {
    HeuristicResult result;
    int start_count = tracker.checkpoint();
    
    // Step 1: Count frequency of each candidate across matching queries
    std::unordered_map<int, int> candidate_frequency;
    
    // Only count frequencies for candidates in the initial pool
    for (int candidate : initial_candidates) {
        int frequency = 0;
        for (const auto& match : matching_queries) {
            // Check if this candidate appears in this query's k-NN results
            if (std::find(match.knn_results.begin(), match.knn_results.end(), candidate) 
                != match.knn_results.end()) {
                frequency++;
            }
        }
        candidate_frequency[candidate] = frequency;
    }
    
    // Step 2: Create vector of candidates with their frequencies
    struct CandidateFreq {
        int id;
        int frequency;
    };
    
    std::vector<CandidateFreq> candidates_sorted;
    candidates_sorted.reserve(initial_candidates.size());
    
    for (int candidate : initial_candidates) {
        candidates_sorted.push_back({candidate, candidate_frequency[candidate]});
    }
    
    // Step 3: Sort by frequency (descending), then by ID for ties
    std::sort(candidates_sorted.begin(), candidates_sorted.end(),
              [](const CandidateFreq& a, const CandidateFreq& b) {
                  if (a.frequency != b.frequency) {
                      return a.frequency > b.frequency;  // Higher frequency first
                  }
                  return a.id < b.id;  // Lower ID first for ties
              });
    
    // Step 4: Evaluate candidates starting from most frequent
    // Continue until budget is exhausted or all candidates are evaluated
    int current_distance_count = tracker.getCount();
    
    for (const auto& cand : candidates_sorted) {
        // Check if we have budget remaining
        if (current_distance_count >= budget) {
            // Budget exhausted - add remaining as unevaluated candidates
            result.candidates.push_back(cand.id);
        } else {
            // Compute actual distance d(query, candidate)
            float actual_distance = tracker.computeDistance(
                query, 
                index_->pointGetter(cand.id), 
                distance_func
            );
            current_distance_count = tracker.getCount();
            
            // Add to evaluated candidates
            result.evaluated_candidates.push_back({actual_distance, cand.id});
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
    summary << "Overlap Heuristic (Budget-aware): "
            << "Evaluated " << evaluated_count << "/" << initial_candidates.size() << " candidates, "
            << "Budget: " << budget << " (used " << result.distance_computations << "), ";
    
    if (!candidates_sorted.empty()) {
        summary << "Max frequency: " << candidates_sorted[0].frequency;
        if (evaluated_count > 0 && evaluated_count < static_cast<int>(candidates_sorted.size())) {
            summary << ", Cutoff at frequency: " 
                    << candidates_sorted[evaluated_count].frequency;
        }
    }
    
    result.summary = summary.str();
    
    return result;
} 