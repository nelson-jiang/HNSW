// -----------------------------------------------------------------------------
// triangle_inequality_heuristic.cxx
//
// Implementation of the Triangle Inequality heuristic for HNSW optimization.
// -----------------------------------------------------------------------------

#include "triangle_inequality.hpp"
#include "../Core/augmentedHNSW.hpp"
#include "../StoredResults/storedResults.hpp"

#include <vector>
#include <utility>
#include <unordered_map>
#include <algorithm>
#include <cmath>




std::vector<std::pair<int, double>> TriangleInequalityHeuristic::filter(std::vector<StoredResults>& matched_queries, const std::vector<double>& d_qt, const Point& q, int budget, AugmentedHNSW* const ahnsw){ // start of method filter(.) defn.



                                                                                                     /* 
                                                                                                     
                                                                                                     Compute the lower bounds for each candidate 

                                                                                                     IMPORTANT: if a candidate appears in multiple queries, we keep the largest lower bound
                                                                                                                    // This is because the triangle inequality is a lower bound, and we want to keep the most restrictive lower bound.
                                                                                                     
                                                                                                     NOTE: no distance computation is done here since distances are already saved
                                                                                                     
                                                                                                     
                                                                                                     */
    std::unordered_map<int, double> candidate_lower_bounds;

    for(size_t i = 0; i < matched_queries.size(); ++i){ // for each matched query (aka training point)
        
        const auto& stored_result = matched_queries[i];

        double distance_q_training = d_qt[i]; // distance between q and this training point


        for(size_t j = 0; j < stored_result.neighbor_ids.size(); ++j){ // for each neighbor (aka candidate) of this training point
            
            int candidate_id = stored_result.neighbor_ids[j];
            double d_candidate_training = stored_result.distances[j]; // distance between this training point and this candidate (aka a neighbor of training)

            double lower_bound = std::abs(distance_q_training - d_candidate_training); // compute the lower bound for this candidate

            if(candidate_lower_bounds.find(candidate_id) == candidate_lower_bounds.end()){candidate_lower_bounds[candidate_id] = lower_bound;}
            else{candidate_lower_bounds[candidate_id] = std::max(lower_bound, candidate_lower_bounds[candidate_id]);} // this is handling the multiple lower-bounds case ---- keep the larger one

        }

    }


                                                                                                    /* Sort the candidates by the lower bounds --- from smallest to largest */
    
    std::vector<std::pair<int, double>> candidates_with_lb;
    for(const auto& [candidate_id, lb] : candidate_lower_bounds){candidates_with_lb.emplace_back(candidate_id, lb);}

    std::sort(candidates_with_lb.begin(), candidates_with_lb.end(), [](const auto& a, const auto& b){return a.second < b.second;}); // sorting the candidates by the lower bounds from smallest to largest



                                                                                                  /* Starting from the smallest lower bound, evaluate d(q,c) for each candidate until the budget is exhausted */
    
    std::vector<std::pair<int, double>> filtered_candidates;

    for(const auto& [candidate_id, lb] : candidates_with_lb){
       
        if(ahnsw->zzd_dc + ahnsw->gl_dc + ahnsw->prepooling_dc + ahnsw->heuristic_dc + ahnsw->completion_dc >= budget){break;} // if the budget is exhausted, break

        const Point& candidate_point = ahnsw->pointGetter(candidate_id);

        double d_qc = ahnsw->distance(q, candidate_point); // compute the distance between q and this candidate

        ahnsw->heuristic_dc++; // update the distance computations for the heuristic phase

        filtered_candidates.emplace_back(candidate_id, d_qc);
    }



   std::sort(filtered_candidates.begin(), filtered_candidates.end(), [](const auto& a, const auto& b){return a.second < b.second;});
   return filtered_candidates;


} // end of method filter(.) defn.








































