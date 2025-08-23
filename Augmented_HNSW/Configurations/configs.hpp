#pragma once

#include <string>
#include <map>
#include "../StoredResults/storedResults.hpp"



struct Configs{ // start of Configs struct defn.

   
    std::multimap<int, StoredResults>* cache_ptr;
    const std::string heuristic;
    const std::string completion;

    Configs(std::multimap<int, StoredResults>* cache_ptr, const std::string& heuristic, const std::string& completion) : cache_ptr(cache_ptr), heuristic(heuristic), completion(completion) {} // Configs constructor 


}; // end of Configs struct defn.


