#pragma once
#include <vector>

struct SearchResults{ // start of SearchResults struct decl.

    int glep_id; // the ground layer entry point ID
    std::vector<int> neighbors_ids; // the IDs of the k nearest neighbors
    std::vector<double> distances; // the distances to the k nearest neighbors

    SearchResults(int glep_id, std::vector<int> neighbors_ids, std::vector<double> distances) : glep_id(glep_id), neighbors_ids(neighbors_ids), distances(distances) {} // SearchResults constructor


}; // end of SearchResults struct decl.