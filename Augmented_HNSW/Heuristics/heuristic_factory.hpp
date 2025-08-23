#pragma once
// -----------------------------------------------------------------------------
// heuristic_factory.hpp
//
// Manager for modular heuristics in HNSW optimization.
// -----------------------------------------------------------------------------

#include "heuristic_base.hpp"
#include "triangle_inequality.hpp"
#include "overlap.hpp"

#include <string>
#include <stdexcept>

class HeuristicFactory{ // start of class HeuristicFactory declaration

    public:

        HeuristicFactory() = default;
        virtual ~HeuristicFactory() = default;
        
        HeuristicBase* getHeuristic(const std::string& name) { // start of function getHeuristic definition
            if(name == "TRI"){return new TriangleInequalityHeuristic();}
            if(name == "OVERLAP"){return new OverlapHeuristic();}
            else{throw std::invalid_argument("Invalid heuristic name: " + name);}
        } // end of function getHeuristic definition
        
 
};  // end of class HeuristicFactory declaration

