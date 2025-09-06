#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <cstdint>
#include <iomanip>

#include "../Augmented_HNSW/StoredResults/storedResults.hpp"
#include "../baseHNSW.hpp"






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


int main(){ // start of main() function


    std::cout << "======== Analyzing Cache Statistics ========= " << std::endl;

    // load the cache
    std::cout << "Loading the cache..." << std::endl;
    std::multimap<int, StoredResults>* cache_ptr = loadCache("cache_gist1M.cache");


    // Count training points per GLEP
    std::cout << "Counting training points per GLEP..." << std::endl;
    std::map<int, int> glep_counts; // mapping glep_id to the number of training points for that glep
    for(const auto& [glep_id, stored_results] : *cache_ptr){glep_counts[glep_id]++;}


    // create frequency distribution 
       // creating a histogram of how many gleps have a specific count of associated training points
    std::map<int, int> frequency_distribution; // mapping [number of associated training points] to [how many gleps have that many training points associated with them]
    int max_tp_count = 0; // tracks the highest number of training points any single GLEP has
    for(const auto& [glep_id, tp_count] : glep_counts){
        frequency_distribution[tp_count]++;
        max_tp_count = std::max(max_tp_count, tp_count);
    }

    // create the `at least` cumulative distribution <==== KEY 
    std::vector<std::pair<int,int>> at_least_distribution;
    int cumulative_gleps = 0;
    for(int curr_tp_count = max_tp_count; curr_tp_count >= 1; --curr_tp_count){ // start from the highest count and work backwards
        if(frequency_distribution.count(curr_tp_count) > 0){cumulative_gleps += frequency_distribution[curr_tp_count];} // if this exact tp count (ie curr_tp_count) exists then add [the amount of gleps with that existing and exact tp count] to cumulative gleps
        if(cumulative_gleps > 0){at_least_distribution.push_back({curr_tp_count, cumulative_gleps});}
    }
    std::reverse(at_least_distribution.begin(), at_least_distribution.end()); // reverse


    // writing statistics to csv file
    std::cout << "Writing Statistics to CSV file..." << std::endl;
    std::ofstream csv_file("Cache Statistics/cache_statistics.csv"); // create a new csv file to write to
    if(!csv_file){std::cerr << "Error: cold not create CSV file" << std::endl; return 1;}

    csv_file << "at_least_training_points_count, num_gleps" << std::endl; // writing the headers
    for(const auto& [tp_count, num_gleps_with_at_least] : at_least_distribution){csv_file << tp_count << "," << num_gleps_with_at_least << std::endl;}

    csv_file.close();




    // print some statistics about the cache
    std::cout << "Total cache entries: " << cache_ptr->size() << std::endl; // total cache entries
    std::cout << "Count of unique GLEPs: " << glep_counts.size() << std::endl; // how many unique gleps
    std::cout << "Maximum training points per GLEP: " << max_tp_count << std::endl; // maximum training points per glep



    std::cout << "Success! You have completed cache analysis" << std::endl;

    delete cache_ptr;
   
    return 0;

} // end of main() function


// compile with this command: g++ -std=c++17 -O3 -o cache_statistics "Cache Statistics/cache_statistics.cxx" baseHNSW.cxx


