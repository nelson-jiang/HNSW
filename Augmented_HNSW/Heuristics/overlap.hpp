#pragma once
// -----------------------------------------------------------------------------
// overlap_heuristic.hpp
//
// Overlap heuristic that prioritizes candidates by frequency
// -----------------------------------------------------------------------------

#include "heuristic_base.hpp"
#include <vector>
#include <utility>

class OverlapHeuristic : public HeuristicBase { // start of class OverlapHeuristic declaration

    public:

        OverlapHeuristic() = default; // default constructor
        
        std::vector<std::pair<int, double>> filter(std::vector<StoredResults>& matched_queries, const std::vector<double>& d_qt, const Point& q, int budget, AugmentedHNSW* const ahnsw) override;
        
    

};  // end of class OverlapHeuristic declaration