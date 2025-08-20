// -----------------------------------------------------------------------------
// simple_knn_strategy.cxx
//
// Implementation of simple k-NN completion strategy.
// -----------------------------------------------------------------------------

/* put includes here */

std::vector<int> SimpleKNNStrategy::complete(std::vector<std::pair<int,double>>& post_heuristics_candidates, const Point& q, int k, int ef, int budget, AugmentedHNSW* const ahnsw) { // start of function complete(.) definition
    
    
    // Simple k-NN: just sort the pre-computed distances and take top-k
      // NO distance computations should be performed here ---- no counts toward the budget
    

    std::sort(post_heuristics_candidates.begin(), post_heuristics_candidates.end(), [](const auto& a, const auto& b){return a.second < b.second;}); // sort the post_heuristics_candidates container by distance to the query


    // Take top-k
    std::vector<int> finalKNN;
    finalKNN.reserve(k);
    for (int i = 0; i < k && i < static_cast<int>(post_heuristics_candidates.size()); ++i) {finalKNN.push_back(post_heuristics_candidates[i].first);}
    
    return finalKNN; // return the final k-NN results

} // end of function complete(.) definition

