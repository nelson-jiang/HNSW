#pragma once
// -----------------------------------------------------------------------------
// simple_knn_strategy.hpp
//
// Simple k-NN completion strategy that computes distances to all filtered
// candidates and returns the k nearest.
// -----------------------------------------------------------------------------

#include "completion_strategy_base.hpp"
#include "../Core/augmentedHNSW.hpp" // for AugmentedHNSW class and for Point alias

#include <vector>
#include <utility>

class SimpleKNNStrategy : public CompletionStrategyBase { // start of class SimpleKNNStrategy declaration

    public:

        SimpleKNNStrategy() = default; // default constructor
        
        std::vector<int> complete(std::vector<std::pair<int,double>>& post_heuristics_candidates, const Point& q, int k, int ef, int budget, AugmentedHNSW* const ahnsw) override;
            
};  // end of class SimpleKNNStrategy declaration

