#pragma once
// -----------------------------------------------------------------------------
// completion_strategy_manager.hpp
//
// Manager for completion strategies - allows users to choose how to complete the k-NN search optimization
// -----------------------------------------------------------------------------

#include "completion_strategy_base.hpp"
#include "simple_knn.hpp"
#include "beam_search.hpp"

#include <string>
#include <stdexcept>


struct CompletionStrategyFactory{ // start of struct CompletionStrategyFactory declaration


    CompletionStrategyFactory() = default; // default constructor
    
    
    CompletionStrategyBase* getStrategy(const std::string& name){ // start of function getStrategy definition
        
        // Get a reference to a specific strategy (for configuration)

        if(name == "SIMPLE"){return new SimpleKNNStrategy();}
        if(name == "BEAM"){return new BeamSearchStrategy();}
        else{throw std::invalid_argument("Strategy not found: " + name);}
        
    } // end of function getStrategy definition


};  // end of struct CompletionStrategyFactory declaration


