#pragma once
// -----------------------------------------------------------------------------
// heuristic_manager.hpp
//
// Manager for modular heuristics in HNSW optimization.
// Allows users to register, configure, and apply different heuristics.
// -----------------------------------------------------------------------------

/* put includes here */

class HeuristicFactory{ // start of class HeuristicFactory declaration

    public:

        HeuristicFactory() = default;
        
        HeuristicBase* getHeuristic(const std::string& name) { // start of function getHeuristic definition
            if(name == "TRI"){return new TIEHeuristic();}
            if(name == "OVERLAP"){return new OverlapHeuristic();}
        } // end of function getHeuristic definition
        
 
};  // end of class HeuristicFactory declaration