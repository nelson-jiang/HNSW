#pragma once
#include <vector>
#include "../../baseHNSW.hpp"



struct StoredResults{ // start of StoredResults struct definition
     
    Point training_point; // the training point
    std::vector<int> neighbor_ids; // the IDs of the k nearest neighbors of the training point
    std::vector<double> distances; // the distances from the training point to its k nearest neighbors
    
    StoredResults() = default;
    StoredResults(const Point& training_point, const std::vector<int>& neighbor_ids, const std::vector<double>& distances) : training_point(training_point), neighbor_ids(neighbor_ids), distances(distances) {}

}; // end of StoredResults struct definition


