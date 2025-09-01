#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <stdexcept>
#include <cstdint>

#include "Augmented_HNSW/StoredResults/storedResults.hpp"
#include "baseHNSW.hpp"





std::multimap<int, StoredResults>* loadCache(const std::string& cache_path){ // start of loadCache(.) function defn.
    
    std::ifstream in(cache_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open cache file for reading: " + cache_path);
    }
    
    std::multimap<int, StoredResults>* cache_ptr = new std::multimap<int, StoredResults>(); // Create multimap on heap

    // Read until end of file
    while (in.peek() != EOF) {
        // Read entry point ID (key)
        int key;
        in.read(reinterpret_cast<char*>(&key), sizeof(key));
        if (!in) break; // End of file or read error
        
        // Read Point dimension
        uint64_t point_dim;
        in.read(reinterpret_cast<char*>(&point_dim), sizeof(point_dim));
        
        // Read Point data
        Point training_point(point_dim);
        in.read(reinterpret_cast<char*>(training_point.data()), 
                point_dim * sizeof(float));
        
        // Read number of neighbors
        uint64_t num_neighbors;
        in.read(reinterpret_cast<char*>(&num_neighbors), sizeof(num_neighbors));
        
        // Read neighbor IDs
        std::vector<int> neighbor_ids(num_neighbors);
        in.read(reinterpret_cast<char*>(neighbor_ids.data()), 
                num_neighbors * sizeof(int));
        
        // Read number of distances
        uint64_t num_distances;
        in.read(reinterpret_cast<char*>(&num_distances), sizeof(num_distances));

        // Read distances
        std::vector<double> distances(num_distances);
        in.read(reinterpret_cast<char*>(distances.data()), 
                num_distances * sizeof(double));
        
        // Check if read was successful
        if (!in && !in.eof()) {
            delete cache_ptr;
            throw std::runtime_error("Error reading cache file");
        }
        
        // Create StoredResults and add to multimap
        StoredResults stored_result(training_point, neighbor_ids, distances);
        cache_ptr->emplace(key, stored_result);
    }
    in.close();

    return cache_ptr;

} // end of loadCache(.) function defn.





int main(){ // main() function

    // build a small multimap
    std::multimap<int, StoredResults> my_multimap;
    my_multimap.insert({1, StoredResults({1.1, 1.1, 1.1}, {1,11,111},{0.1,0.11,0.111})});
    my_multimap.insert({2, StoredResults({2.2, 2.2, 2.2}, {2, 22, 222}, {0.2, 0.22, 0.222})});
    my_multimap.insert({3, StoredResults({3.3, 3.3, 3.3}, {3, 33, 333}, {0.3, 0.33, 0.333})});
    my_multimap.insert({1, StoredResults({1111, 1111, 1111}, {11, 11, 11}, {11.1,11.1,11.1})});



     // save the multimap to a file
     std::cout << "Saving the cache to a file..." << std::endl;
     const std::string save_cache_path = "my_test_multimap.cache";
    std::ofstream out(save_cache_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open cache file to save to for writing");
    }
    // Write each cache entry
    for (const auto& [key, stored_result] : my_multimap) {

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



     // load the multimap from the file

     std::cout << "Loading the cache from the file..." << std::endl;
     
     const std::string test_cache_path = "my_test_multimap.cache";

     std::multimap<int, StoredResults>* loaded_multimap_ptr = loadCache(test_cache_path);







     // print the multimap to the console
     for(const auto& [key, stored_result] : *loaded_multimap_ptr){

        std::cout << "Key: " << key << std::endl;
        
        std::cout << "Training Point: ";
        for (float val : stored_result.training_point) {
                    std::cout << val << " ";
        }
        std::cout << std::endl;


        std::cout << "Neighbor IDs: ";
        for(int neighbor_id : stored_result.neighbor_ids){
            std::cout << neighbor_id << " ";
        }
        std::cout << std::endl;



        std::cout << "Distances: ";
        for(double distance : stored_result.distances){
            std::cout << distance << " ";
        }
        std::cout << std::endl;
        std::cout << "--------------------------------" << std::endl;

     }
     
     delete loaded_multimap_ptr;


    return 0;
} // end of main() function


