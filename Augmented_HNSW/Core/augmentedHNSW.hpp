#pragma once
#include "../../baseHNSW.hpp"
#include "../Tracker/tracker.hpp"
#include "../SearchResults/searchResults.hpp"
#include "../StoredResults/storedResults.hpp"


/*
// Forward declarations
class HeuristicManager;
class CompletionStrategyManager;
*/



class AugmentedHNSW : public BaseHNSW{ // start of AugmentedHNSW class declaration


    public:
          
          AugmentedHNSW(int M, int Mmax, int Mmax0, int efC, double mL); 

          SearchResults searchKNNAugmented(const Point& q, int k, int budget, const std::string& heuristic_name, const std::string& completion_name, std::multimap<int, StoredResults>* cache_ptr,  int ef = 200, int match_threshold = 5, int max_matches = 50, int closest_matches = 20);

          std::vector<double> getAvgDistanceComputations();

          void resetTracker();
   

    private:
           

           Tracker t; // tracking AVERAGE distance computations
           

           int zzd_dc; // zigzag down distance computations for a SINGLE query
           int gl_dc; // ground layer distance computations for a SINGLE query
           int prepooling_dc; // pre-pooling distance computations for a SINGLE query
           int heuristic_dc; // heuristic distance computations for a SINGLE query
           int completion_dc; // completion distance computations for a SINGLE query




           std::vector<int> searchLayerAugmented(const Point &q, int ep, int ef, int lc /*int budget, const std::string& stage*/);

           std::vector<double> distance_to_neighbors(const Point& q, const std::vector<int>& neighbors_ids); // a private method for computing the distances to the neighbors

           





           // a private method here for finding ground layer entry point
              // searchKNN will call this method
            

           // a private method here for finding matching training points





           // a private method here for taking random maxMatches training points

           // a private method here for taking closest training points


           
           // 

    
    
           


}; // end of AugmentedHNSW class declaration