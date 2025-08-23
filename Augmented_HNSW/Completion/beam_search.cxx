// -----------------------------------------------------------------------------
// beam_search_strategy.cxx
// -----------------------------------------------------------------------------

#include "beam_search.hpp"
#include "completion_strategy_base.hpp"
#include "../Core/augmentedHNSW.hpp"

#include <vector>
#include <utility>
#include <unordered_set>
#include <queue>
#include <functional>
#include <algorithm>


std::vector<int> BeamSearchStrategy::complete(std::vector<std::pair<int,double>>& post_heuristics_candidates, const Point& q, int k, int ef, int budget, AugmentedHNSW* const ahnsw) { // start of BeamSearchStrategy's function complete(.) definition
    
    

                                                                                                       /* Preliminaries */
    std::unordered_set<int> visited; // Initialize visited set with all candidate nodes
    std::priority_queue<std::pair<double,int>, std::vector<std::pair<double,int>>, std::greater<>> C; // C: candidates to explore (min-heap by distance)
    std::priority_queue<std::pair<double,int>> W; // W: current k-NN candidates (max-heap by distance)
    const int lc = 0; // ground layer
    
    
    // Initialize beam with all post-heuristic candidates
    for (const auto& [node_idx, dist] : post_heuristics_candidates) {
        visited.insert(node_idx);
        C.emplace(dist, node_idx);
        W.emplace(dist, node_idx);
        
        // Keep W size at most ef
        if ((int)W.size() > ef) {
            W.pop();
        }
    }

                                                                                  /* The Heart ---- Beam Search */
    while(!C.empty()) { // start of the beam search

        if (ahnsw->zzd_dc + ahnsw->gl_dc + ahnsw->prepooling_dc + ahnsw->heuristic_dc + ahnsw->completion_dc >= budget){break;}   // Check if we've exceeded budget
       
        auto [d_c, c] = C.top();
        C.pop();
        
        auto [d_f, f] = W.top();
        
        if(d_c > d_f) break;
        
        for(int e : ahnsw->nodes[c].neighbors[lc]) {

            if(visited.count(e)) continue;
            
            visited.insert(e);
            
            if (ahnsw->zzd_dc + ahnsw->gl_dc + ahnsw->prepooling_dc + ahnsw->heuristic_dc + ahnsw->completion_dc >= budget){break;}  // Check budget before distance computation
            
            
            double d_e = ahnsw->distance(q, ahnsw->nodes[e].data);
            ahnsw->completion_dc++; 

            
            if((int)W.size() < ef || d_e < W.top().first) {
                C.emplace(d_e, e);
                W.emplace(d_e, e);
                
                if((int)W.size() > ef) W.pop();
            }
        }
    } // end of the beam search
    
   
                                                                                   /* Conclusion */
    
    // W contains our best candidates, but we need to extract them properly
        // First collect all results from W
    std::vector<std::pair<double, int>> results; results.reserve(W.size());
    while (!W.empty()) {
        results.push_back({W.top().first, W.top().second});
        W.pop();
    }
    std::sort(results.begin(), results.end()); // Sort by distance (ascending) to get best k


    // take the top k results
    std::vector<int> finalKNN;
    int num_results = std::min(k, static_cast<int>(results.size()));
    for (int i = 0; i < num_results; ++i) {
        finalKNN.push_back(results[i].second);
    }
    return finalKNN;



} // end of BeamSearchStrategy's function complete(.) definition


