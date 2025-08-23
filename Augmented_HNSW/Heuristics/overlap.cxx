// -----------------------------------------------------------------------------
// overlap_heuristic.cxx
//
// Simple overlap-based heuristic implementation
// -----------------------------------------------------------------------------

#include "overlap.hpp"
#include "../Core/augmentedHNSW.hpp"
#include "../StoredResults/storedResults.hpp"

#include <vector>
#include <utility>
#include <unordered_map>
#include <algorithm>



std::vector<std::pair<int, double>> OverlapHeuristic::filter(std::vector<StoredResults>& matched_queries, const std::vector<double>& d_qt, const Point& q, int budget, AugmentedHNSW* const ahnsw) { // start of method filter(.) defn.

                                                                     /* Find the frequency of each candidate */
    
    std::unordered_map<int,int> candidate_frequency;
    for(const auto& stored_result : matched_queries){ // Count how often each candidate appears across all matched queries
        for(int candidate_id : stored_result.neighbor_ids){candidate_frequency[candidate_id]++;}
    }

                                                                    /* Sort the candidates by frequency */
    
    std::vector<std::pair<int,int>> candidates_sorted;
    for(const auto& [candidate_id, frequency] : candidate_frequency){candidates_sorted.push_back({candidate_id, frequency});} // put {candidate_id, frequency} pairs into the candidates_sorted container

    std::sort(candidates_sorted.begin(), candidates_sorted.end(), [](const auto& a, const auto& b){ // sorting that candidates_sorted container
        if(a.second != b.second){return a.second > b.second;} // first sort by frequency in descending order --- most frequent comes first
        return a.first < b.first; // for frequecy ties, sort by candidate_id in ascending order -- lower id comes first
    });
        
                                             /* Starting from the most frequent candidates, evaluate d(q,c) for each candidate until the budget is exhausted */
    
    std::vector<std::pair<int,double>> filtered_candidates;
    for(const auto& [candidate_id, frequency] : candidates_sorted){
        if(ahnsw->zzd_dc + ahnsw->gl_dc + ahnsw->prepooling_dc + ahnsw->heuristic_dc + ahnsw->completion_dc >= budget){break;} // check if we've exceeded the budget
        
        const Point& candidate_point = ahnsw->pointGetter(candidate_id);
        double d_c = ahnsw->distance(q, candidate_point); // compute the distance between the query and the candidate

        ahnsw->heuristic_dc++; // update the distance computations for the heuristic phase

        filtered_candidates.push_back({candidate_id, d_c});
    }


    std::sort(filtered_candidates.begin(), filtered_candidates.end(),[](const auto& a, const auto& b){return a.second < b.second;});


    return filtered_candidates;



} // end of method filter(.) defn.













