#pragma once
// -----------------------------------------------------------------------------
// triangle_inequality_heuristic.hpp

// -----------------------------------------------------------------------------

#include "heuristic_base.hpp"
#include <vector>
#include <utility>

class TriangleInequalityHeuristic : public HeuristicBase { // start of class TriangleInequalityHeuristic declaration

    public:

        TriangleInequalityHeuristic() = default; // default constructor

        std::vector<std::pair<int, double>> filter(std::vector<StoredResults>& matched_queries, const std::vector<double>& d_qt, const Point& q, int budget, AugmentedHNSW* const ahnsw) override;
    


}; // end of class TriangleInequalityHeuristic declaration



