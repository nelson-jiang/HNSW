// --------------------------------------------------------------------
    // buildSaveCache.cxx

    // This file is used to build and save a cache storing training points
// --------------------------------------------------------------------
#include <iostream>
#include <vector>
#include <map>
#include <string>
#include <fstream>
#include <stdexcept>
#include <climits>
#include <cstdint>
#include "Augmented_HNSW/Core/augmentedHNSW.hpp"
#include "Loaders/fvec_loader.hpp"
#include "Augmented_HNSW/SearchResults/searchResults.hpp"
#include "Augmented_HNSW/StoredResults/storedResults.hpp"



int main(){ // start of main() function
               // this is where all of the action occurs



                                                                                                           /* Load */
    
    std::cout << "Instantiating and Loading an instance of AugmentedHNSW index" << std::endl;                                              
    AugmentedHNSW AHNSW(0,0,0,0,0.0); // instantiate an AugmentedHNSW object with dummy parameters --- the parameters will be overriden by the loadIndex() method
    AHNSW.loadIndex("hnswIndex_gist1M.hnsw"); // load the prebuilt Index into the AugmentedHNSW instance


    std::cout << "Loading the training points..." << std:: endl;
    
    const std::string training_path = "Datasets/gist1M/gist_learn.fvecs";
    const int num_training_points = 500000;      // 500,000 training points

    FvecLoader training_loader(training_path);
    std::vector<Point> training_points_container;
    Point p;

    while(training_loader.next(p) && (int)training_points_container.size() < num_training_points) {
        training_points_container.push_back(p);
        if (training_points_container.size() % 100000 == 0) { // printing progress every 100000 points
            std::cout << "Loaded " << training_points_container.size() << " points" << std::endl;
        }
    }
    std::cout << "Total loaded: " << training_points_container.size() << " training points" << std::endl;



                                                                                                 /* Query Training Points and Store Results Into Cache */
    
    std::cout << "Querying the training points and storing results into Cache..." << std::endl;
    
    std::multimap<int, StoredResults>* cache_ptr = new std::multimap<int, StoredResults>(); // instantiate a multimap on the Heap to act as the cache
                                                                                                // KEY: ground layer entry point ID, VALUE: StoredResults object

    
    
    for(size_t i = 0; i < training_points_container.size(); ++i){ // start of looping through all of the training points
        
        
        Point current_training_point = training_points_container[i]; // grab the current training point
        
        // Parameters for querying training points with augmented search
        int k = 10;
        int budget = INT_MAX;
        const std::string heuristic_choice = "";
        const std::string completion_choice = "";
        std::multimap<int, StoredResults>* cache_to_use = nullptr;
        SearchResults current_search_results = AHNSW.searchKNNAugmented(current_training_point, k, budget, heuristic_choice, completion_choice, cache_to_use /*more parameters here but they're set to defaults*/); // peform augmented search for current training point's k nearest neighbors


        // grab the results `pieces` from the current search
        int current_glep_id = current_search_results.glep_id;
        std::vector<int> k_nearest_neighbors_id = current_search_results.neighbors_ids;
        std::vector<double> k_nearest_neighbors_distances = current_search_results.distances;


        StoredResults current_stored_results(current_training_point, k_nearest_neighbors_id, k_nearest_neighbors_distances); // instantiate a StoredResults instance
        cache_ptr->emplace(current_glep_id, current_stored_results); // place the current StoredResults instance into the cache
                                                                        // KEY is ground layer entry point ID
                                                                       // VALUE is the StoredResults instance
        


        if((i+1) % 1000 == 0){ // printing progress counter for every 1000 points
            std::cout << "Queried and stored " << (i+1) << " training points" << std::endl;
        }

        
    } // end of looping through all of the training points                                         

    // NOTE: Cache was built using ef of 1000 


                                                                                                     /* Save the Cache */
    

    std::cout << "Saving the cache to a file..." << std::endl;

    const std::string save_cache_path = "cache_gist1M.cache";

    std::ofstream out(save_cache_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open cache file to save to for writing");
    }

    // Write each cache entry
    for (const auto& [key, stored_result] : *cache_ptr) {

        // This loop visits EVERY key-value pair individually --- even if multiple pairs have the same key

        // Write the key (Entry point ID)
        out.write(reinterpret_cast<const char*>(&key), sizeof(key));
    
        // Write StoredResults.training_point (Point = vector<float>)
        uint64_t point_dim = stored_result.training_point.size(); 
        out.write(reinterpret_cast<const char*>(&point_dim), sizeof(point_dim));
        out.write(reinterpret_cast<const char*>(stored_result.training_point.data()), 
                point_dim * sizeof(float));
    
        // Write StoredResults.neighbor_ids (vector<int>)
        uint64_t num_neighbors = stored_result.neighbor_ids.size();
        out.write(reinterpret_cast<const char*>(&num_neighbors), sizeof(num_neighbors));
        out.write(reinterpret_cast<const char*>(stored_result.neighbor_ids.data()), 
                num_neighbors * sizeof(int));
    
        // Write StoredResults.distances (vector<double>)
        uint64_t num_distances = stored_result.distances.size();
        out.write(reinterpret_cast<const char*>(&num_distances), sizeof(num_distances));
        out.write(reinterpret_cast<const char*>(stored_result.distances.data()), 
                num_distances * sizeof(double));
    }

    out.close();

    



    delete cache_ptr;
    std::cout << "Success! You have successfully built and saved the Cache" << std::endl;
    return 0;


} // end of main() function
















