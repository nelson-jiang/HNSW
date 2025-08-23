#pragma once
// -----------------------------------------------------------------------------
// completion_strategy_base.hpp

// Base class for modular completion strategies in AugmentedHNSW.

// -----------------------------------------------------------------------------

#include "../Core/augmentedHNSW.hpp" // for AugmentedHNSW class and for Point alias

#include <vector>
#include <utility>



class CompletionStrategyBase { // start of class CompletionStrategyBase declaration

    public:

        CompletionStrategyBase() = default; // default constructor
        virtual ~CompletionStrategyBase() = default; // default destructor
        
        virtual std::vector<int> complete(std::vector<std::pair<int,double>>& post_heuristics_candidates, const Point& q, int k, int ef, int budget, AugmentedHNSW* const ahnsw) = 0; // abstract method
    
 
};  // end of class CompletionStrategyBase declaration

