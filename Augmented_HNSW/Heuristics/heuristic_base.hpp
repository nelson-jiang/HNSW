#pragma once
// -----------------------------------------------------------------------------
// heuristic_base.hpp
//
// Base class for modular HNSW optimization heuristics.
// Each heuristic can be independently chosen and applied by the user.
// -----------------------------------------------------------------------------

#include "../Core/augmentedHNSW.hpp"
#include "../StoredResults/storedResults.hpp"

#include <vector>
#include <utility>




class HeuristicBase { // start of class HeuristicBase declaration

    public:

        HeuristicBase() = default;
        virtual ~HeuristicBase() = default;

        virtual std::vector<std::pair<int, double>> filter(std::vector<StoredResults>& matched_queries, const std::vector<double>& d_qt, const Point& q, int budget, AugmentedHNSW* const ahnsw) = 0; // abstract method
    
    
};  // end of class HeuristicBase declaration

