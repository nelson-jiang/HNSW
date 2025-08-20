// -----------------------------------------------------------------------------
// augmented_hnsw.cxx
//
// Augmented HNSW implementation 
// -----------------------------------------------------------------------------

#include <stdexcept>
#include <vector>
#include <unordered_set>
#include <queue>
#include <utility>
#include <functional>
#include <string>
#include <map>
#include <algorithm>
#include "augmentedHNSW.hpp"
#include "../SearchResults/searchResults.hpp"
#include "../StoredResults/storedResults.hpp"






/*
#include "../HNSW_Heuristics/heuristic_manager.hpp"
#include "../HNSW_Heuristics/heuristic_base.hpp"
#include "../HNSW Completion Phase/completion_strategy_manager.hpp"
#include "../HNSW Completion Phase/beam_search_strategy.hpp"
#include <queue>
#include <unordered_set>
#include <algorithm>
#include <random>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <fstream> // Added for file operations
#include <iostream> // Added for debug output
#include <set>     // Added for std::set
#include <map>     // Added for std::map

#include "../HNSW_Heuristics/triangle_inequality_heuristic.hpp" // Added for Triangle Inequality
#include "../HNSW_Heuristics/overlap_heuristic.hpp" // Added for Overlap Heuristic

*/



AugmentedHNSW::AugmentedHNSW(int M, int Mmax, int Mmax0, int efC, double mL) : BaseHNSW(M, Mmax, Mmax0, efC, mL), t(){} // constructor for AugmentedHNSW class defn.



SearchResults AugmentedHNSW::searchKNNAugmented(const Point& q, int k, int budget, const std::string& heuristic_name, const std::string& completion_name, std::multimap<int, StoredResults>* cache_ptr,  int ef, int match_threshold, int max_matches, int closest_matches) { // start of searchKNNAugmented(.) method defn.
    

                                                                                    /*  Reset the `pieces` distance computations for a new query */
    int zzd_dc = 0;
    int gl_dc = 0;
    int prepooling_dc = 0;
    int heuristic_dc = 0;
    int completion_dc = 0;
    
                                                                                        /*  Get the GLEP for the query */
    
    if (global_ep < 0) {throw std::logic_error("The Index is empty --- kNN search terminated");} // if the Index is empty...throw an error
        
    
    int ep = global_ep; // start at the global entry point id
    int L = nodes[ep].level; // L is how many total layers there are in the Index
   

    
    for(int lc = L; lc >= 1; --lc) { // Greedy search from top layer (layer L) down to layer 1
                                        // This finds the entry point at every upper layer

        if (zzd_dc + gl_dc + prepooling_dc + heuristic_dc + completion_dc >= budget) {throw std::logic_error("The budget is exhausted when trying to get the GLEP --- kNN search terminated");} // if the budget is exhausted when trying to get the GLEP... throw an error
            

        std::vector<int> upper_layer_results = searchLayerAugmented(q, ep, 1, lc, budget, "ZZD");  // ef=1 for greedy search on upper layers

        if(upper_layer_results.empty()){throw std::logic_error("The budget is exhausted when trying to get the GLEP --- kNN search terminated");} // if no results on this layer then it means the budget is exhausted when trying to get the GLEP... throw an error

        ep = getNearest(q, upper_layer_results); // amongst search layer's results,grab the nearest neighbor id to act as the entry point for the subsequent (one-below) layer
    }
    
    int current_query_glep = ep; // grab the current query's glep
                                      // the ep after we've walked down the upper layers (ie layers 1 to L) is the GLEP for the current query
                                

   





                                                                                     /* Get the matched training points for the query */
    
    std::vector<StoredResults> matched_queries; // initialize a container for the matched training points
    if(cache_ptr){
        
        auto range = cache_ptr->equal_range(current_query_glep); // grab all entries with the current_query_glep as the KEY
        
        for(auto it = range.first; it != range.second; ++it){ // putting all the matching StoredResults into the matched_queries container
            matched_queries.push_back(it->second);
        }
    }
    
    
    
                                                                                           /* FORK IN THE ROAD */

    std::vector<int> kNN;
    std::vector<double> kNN_distances;
    if (!cache_ptr || matched_queries.size() < static_cast<size_t>(match_threshold)) { // Case 1: Caching disabled OR less than matching_threshold similar queries --> perform ordinary HNSW search while respecting the Budget constraint
        

        
        if (zzd_dc + gl_dc + prepooling_dc + heuristic_dc + completion_dc < budget) { // if the budget is still available to search the ground layer...
            
            kNN = searchLayerAugmented(q, current_query_glep, ef, 0, budget, "GL"); // search the ground layer for kNN using the given beam width ef
            
            std::sort(kNN.begin(), kNN.end(), [&](int a, int b){return distance(q, nodes[a].data) < distance(q, nodes[b].data);}); // sort the obtained results by distance to the query
                                                                                                                                  // NOTE: SearchLayerAugmented(.) does not sort the results by the distance to the query
            if((int)kNN.size() > k){kNN.resize(k);} // only keep the best k results
            kNN_distances = distance_to_neighbors(q,kNN); // compute the distances to the kNN1 results 

        } 
        else {throw std::logic_error("The budget is exhausted when trying to search the ground layer --- kNN search terminated");} // if the budget is exhausted when trying to start searching the ground layer...throw an error
        


        t.addSearchStatistic(zzd_dc, gl_dc, prepooling_dc, heuristic_dc, completion_dc);
        SearchResults query_search_results(current_query_glep, kNN, kNN_distances); // instantiate a SearchResults instance for the current query
        return query_search_results; // return the SearchResults instance
        
    } // end of Case 1
    else { // Case 2: Caching enabled AND at least match_threshold similar queries --> use optimization approach


                                                               /* Randomly sample up to maxQueries from matched_queries*/
        
        if(matched_queries.size() > static_cast<size_t>(max_matches)){
            
            // create a random number generator
            std::random_device rd; 
            std::mt19937 gntr(rd());

            std::sample(matched_queries.begin(), matched_queries.end(), matched_queries.begin(), max_matches, gntr); // randomly rearrange the matched_queries container

            matched_queries.resize(max_matches); // only keep the first max_matches results

        }

                                                             /* Grab the closest closest_matches training points from the sample */
        std::vector<std::pair<StoredResults, double>> matched_with_distances;
        matched_with_distances.reserve(matched_queries.size());

        for(auto stored_result : matched_queries){
            double d_qt = distance(q, stored_result.training_point);
            matched_with_distances.emplace_back(stored_result, d_qt);
            prepooling_dc++;
        }

        std::sort(matched_with_distances.begin(), matched_with_distances.end(), [](const auto& a, const auto& b){return a.second < b.second;}); // sort by d_qt

        if(matched_with_distances.size() > static_cast<size_t>(closest_matches)){matched_with_distances.resize(closest_matches);} // keep only the closest matches

        matched_queries.clear();
        std::vector<double> dqt_vec;
        for(auto& [stored_result, d_qt] : matched_with_distances){
            matched_queries.push_back(stored_result);
            dqt_vec.push_back(d_qt);
        }

        
        
        
                                                                       /* Heuristics Phase*/

        HeuristicsStrategyFactory hsf; // instantiate a HeuristicsStrategyFactory instance
        HeuristicsStrategyBase* hs = hsf.getStrategy(heuristic_name); // get a ptr to the Heuristic Strategy via the HeuristicsStrategyFactory
                                                                             // base ptr is pointing to a der. class instance is allowed
        std::vector<std::pair<int,double>> post_heuristics_candidates = hs->filter(matched_queries, dqt_vec, q, budget, this); // filter the candidates via POLYMORPHISM
                                                                                                                 // filter(.) is virtual so it will dispatch to the appropriate class's filter(.) method


    

                                                                                                                 
                                                                     /* Completion Phase */

        CompletionStrategyFactory csf; // instantiate a CompletionStrategyFactory instance
        CompletionStrategyBase* cs = csf.getStrategy(completion_name); // get a ptr to the Completion Strategy via the CompletionStrategyFactory
                                                                          // base ptr is pointing to a der. class instance is allowed
        kNN = cs->complete(post_heuristics_candidates, q, k, ef, budget, this); // complete the k-NN search via POLYMORPHISM
                                                                 // complete(.) is virtual so it will dispatch to the appropriate class's complete(.) method
        



        t.addSearchStatistic(zzd_dc, gl_dc, prepooling_dc, heuristic_dc, completion_dc);
        SearchResults query_search_results(current_query_glep, kNN, kNN_distances); // instantiate a SearchResults instance for the current query
        return query_search_results; // return the SearchResults instance

    } // end of case 2

} // end of searchKNNAugmented(.) method defn.



std::vector<double> AugmentedHNSW::getAvgDistanceComputations(){return t.getStatistic();}

void AugmentedHNSW::resetTracker(){t.reset();}







                                                                              /* AUGMENTEDHNSW PRIVATE METHODS DEFN.*/

std::vector<int> AugmentedHNSW::searchLayerAugmented(const Point &q, int ep, int ef, int lc, int budget, const std::string& stage) { // start of searchLayerAugmented(.) method defn.
    
                                                                                        /* Preliminaries*/
    std::unordered_set<int> visited;
    visited.insert(ep);
    
    std::priority_queue<std::pair<double,int>, std::vector<std::pair<double,int>>, std::greater<>> C;
    std::priority_queue<std::pair<double,int>> W;
    
    
    double d0 = distance(q, nodes[ep].data);
    C.emplace(d0, ep);
    W.emplace(d0, ep);
    
                                                                                  /* The Heart ---- Beam Search */
    while(!C.empty()) { // start of the beam search

        if (zzd_dc + gl_dc + prepooling_dc + heuristic_dc + completion_dc >= budget){break;}   // Check if we've exceeded budget
       
        
        auto [d_c, c] = C.top();
        C.pop();
        
        auto [d_f, f] = W.top();
        
        if(d_c > d_f) break;
        
        for(int e : nodes[c].neighbors[lc]) {
            if(visited.count(e)) continue;
            
            visited.insert(e);
            
            
            if (zzd_dc + gl_dc + prepooling_dc + heuristic_dc + completion_dc >= budget){break;}  // Check budget before distance computation
            
            
            double d_e = distance(q, nodes[e].data);
            if(stage == "ZZD"){zzd_dc++;}
            if(stage == "GL"){gl_dc++;} 

            
            if((int)W.size() < ef || d_e < W.top().first) {
                C.emplace(d_e, e);
                W.emplace(d_e, e);
                
                if((int)W.size() > ef) W.pop();
            }
        }
    } // end of the beam search
    
   
                                                                      /* Conclusion */
    std::vector<int> layer_results;
    while(!W.empty()) {
        layer_results.push_back(W.top().second);
        W.pop();
    }

    return layer_results;


} // end of searchLayerAugmented(.) method defn.



std::vector<double> AugmentedHNSW::distance_to_neighbors(const Point& q, const std::vector<int>& neighbors_ids){ // start of distance_to_neighbors(.) method defn.
    
                                        /* Returns a vector of distances corresponding to the neighbors */

    std::vector<double> kNN_distances(neighbors_ids.size()); // initialize a container for the distances
    for(size_t j = 0; j < neighbors_ids.size(); ++j){ // start of processing the neighbors 
            
        int current_neighbor_id = neighbors_ids[j]; // grab the neighbor id
        Point current_neighbor_point = pointGetter(current_neighbor_id); // grab the actual neighbor POINT

        
        double dist_bw_q_and_current_neighbor = distance(q,current_neighbor_point); // compute distance

        kNN_distances[j] = dist_bw_q_and_current_neighbor; // fill in the distance container

    } // end of processing the neighbors

    return kNN_distances;

} // end of distance_to_neighbors(.) method defn.














