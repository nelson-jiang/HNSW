// ------------------------------------------------------
    // benchmarking.cxx

    // This file is used to benchmark the HNSW index
// ------------------------------------------------------


#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <unordered_set>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <cstdint>
#include <climits>
#include <iomanip>

#include "Augmented_HNSW/Core/augmentedHNSW.hpp"
#include "Augmented_HNSW/StoredResults/storedResults.hpp"
#include "Augmented_HNSW/SearchResults/searchResults.hpp"
#include "Augmented_HNSW/Configurations/configs.hpp"
#include "Loaders/fvec_loader.hpp"
#include "Loaders/ivec_loader.hpp"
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





int main(){ // start of main() function
               // this is where all of the action occurs


    std::cout << "=========== Benchmarking the Augmented HNSW Index on testing points =================" << std::endl;

                                                                   /* Loading index and cache */

    std::cout << "Loading pre-built index and cache..." << std::endl;

    AugmentedHNSW AHNSW(0,0,0,0,0.0); // instantiate an AugmentedHNSW object with dummy parameters --- the parameters will be overriden by the loadIndex() method
    AHNSW.loadIndex("hnswIndex_gist1M.hnsw"); // load the prebuilt Index into the AugmentedHNSW instance

    std::multimap<int, StoredResults>* cache_ptr = loadCache("cache_gist1M.cache"); // load the prebuilt cache into the cache ptr
    

    
                                                                     /* Loading testing queries*/
    
    std::cout << "Loading testing points..." << std::endl;

    const std::string testing_points_path = "Datasets/gist1M/gist_query.fvecs";
    const int num_testing_points = 1000; // 1000 testing points

    FvecLoader test_loader(testing_points_path);
    std::vector<Point> testing_points_container; // a container to store the testing points
    Point p;
    while(test_loader.next(p) && (int)testing_points_container.size() < num_testing_points) {
        testing_points_container.push_back(p);
        if (testing_points_container.size() % 100 == 0) { // printing progress every 100 points
            std::cout << "Loaded " << testing_points_container.size() << " points" << std::endl;
        }
    }
    std::cout << "Total loaded: " << testing_points_container.size() << " testing points" << std::endl;



                                                                        /* Loading ground truths */
    std::cout << "Loading ground truths ... " << std::endl;

    const std::string groundtruth_path = "Datasets/gist1M/gist_groundtruth.ivecs";

    IvecLoader gt_loader(groundtruth_path);
    std::vector<std::vector<int>> groundtruth_container; // container to store the ground truths for each query
    groundtruth_container.reserve(num_testing_points);

    std::vector<int> gt_neighbors;
    int loaded_gt = 0;

    while(gt_loader.next(gt_neighbors) && loaded_gt < num_testing_points){
        groundtruth_container.push_back(gt_neighbors);
        loaded_gt++;
    }

    std::cout << "Total loaded: " << groundtruth_container.size() << " ground truths" << std::endl;



    const std::string results_path = "Augmented_HNSW/Benchmarks/Benchmark GIST1M/1Results/" ; // Augmented_HNSW/Benchmarks/Benchmark GIST1M/1Results/ 



                                                                         /* Doing the benchmarking */

    
    // create CSV file for writing results                                                                     
    std::ofstream csv_file(results_path + "benchmark_results.csv");
    if(!csv_file){std::cerr << "Error: could not create CSV file in /1Results directory" << std::endl; return 1;}
    csv_file << "config_name, budget, avg_recall, avg_total_dc, glep_dc, prepooling_dc, heuristics_dc, completion_dc, original_search_dc" << std::endl; // write CSV headers                                                             


    std::cout << "Benchmarking the Augmented HNSW Index..." << std::endl;


    std::vector<Configs> all_configs = { // a container to store all the configuration instances to test --- there are exactly FIVE
        Configs(nullptr, "", ""), // the original HNSW search baseline
        Configs(cache_ptr, "TRI", "SIMPLE"), // the Augmented Search with the TRI heuristic and SIMPLE completion
        Configs(cache_ptr, "TRI", "BEAM"), // the Augmented Search with the TRI heuristic and BEAM completion
        Configs(cache_ptr, "OVERLAP", "SIMPLE"), // the Augmented Search with the OVERLAP heuristic and SIMPLE completion
        Configs(cache_ptr, "OVERLAP", "BEAM") // the Augmented Search with the OVERLAP heuristic and BEAM completion
    };
    
    for(const Configs& each_config : all_configs){ // loop through all the Configurations
                                                                
        
        std::cout << "Configuration: "; 
        if(each_config.cache_ptr){std::cout << "Cache ";} else{ std::cout << "No Cache --- Original" << std::endl;}
        if(!each_config.completion.empty() && !each_config.heuristic.empty()){std::cout << "+ " << each_config.heuristic << " + " << each_config.completion << std::endl;}
        



        std::vector<int> budgets = {1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000}; // the Budgets to use for the Augmented Search

        for(int each_budget : budgets){ // loop through all the Budgets
            
            std::cout << "  Using Budget: " << each_budget << std::endl;

            std::vector<double> recalls; recalls.reserve(testing_points_container.size()); // container the store the recalls for each testing point

            for(size_t i = 0; i < testing_points_container.size(); ++i){ // loop through all the Testing points
                
                const Point& current_testing_point = testing_points_container[i];
                int k_to_use = 10;
                // use each_budget as the budget
                const std::string heuristic_to_use = each_config.heuristic;
                const std::string completion_to_use = each_config.completion;
                std::multimap<int, StoredResults>* cache_to_use = each_config.cache_ptr;
                SearchResults search_results = AHNSW.searchKNNAugmented(current_testing_point, k_to_use, each_budget, heuristic_to_use, completion_to_use, cache_to_use, 1000, 1, 50, 5); // do the Augmented Search

                std::vector<int> kNN = search_results.neighbors_ids; // grab the `predicted` kNN for the current testing point
                
                   
                
                // compare the grabbed `predicted` kNN with the ground truth kNN
    
                std::unordered_set<int> gt_set(groundtruth_container[i].begin(), groundtruth_container[i].begin() + std::min(k_to_use, (int)groundtruth_container[i].size())); // convert the ground truth to a set using the first k_to_use elements of the ground truth

                int num_correct = 0; for(int each_kNN : kNN){if(gt_set.count(each_kNN)){num_correct++;}} // count matches

                double recall = (double)num_correct / std::min(k_to_use, (int)groundtruth_container[i].size()); recalls.push_back(recall); // calculate the recall for the current testing point

                
        
            } // end of looping through all the Testing points
            
            std::vector<double> avg_distance_computations = AHNSW.getAvgDistanceComputations();  // get the average total distance computations for the current configuration and budget
                                                                                                      // get the average distance computations BREAKDOWN for the current configuration and budget
            
            
            double avg_recall = (!recalls.empty()) ? (std::accumulate(recalls.begin(), recalls.end(), 0.0) / recalls.size()) : 0.0; // get the average recall@k for the current configuration and budget
                                                                                                                                        // if recalls not empty, do left of the :, else do right of the :
            
            
            // write the results for the [current config and budget] to csv file
            std::string config_name;
            if(!each_config.cache_ptr){config_name = "baseline";}
            else{config_name = "cache + " + each_config.heuristic + " + " + each_config.completion;}

            csv_file << config_name << ","
                     << each_budget << ","
                     << std::fixed << std::setprecision(6) << avg_recall << "," // write recall
                     << std::fixed << std::setprecision(2) << avg_distance_computations[0] << ",";  // write total dc
            if(each_config.cache_ptr){ // current config is one of the optimizations 
                csv_file << avg_distance_computations[1] << "," // write glep dc
                         << avg_distance_computations[3] << "," // write prepooling dc
                         << avg_distance_computations[4] << "," // write heuristics dc
                         << avg_distance_computations[5] << "," // write completion dc
                         << "0"; // write original search dc (not used in cached case)
            }
            else{ // current config is original hnsw search
                csv_file << avg_distance_computations[1] << "," // write glep dc
                         << "0" << ","  // write prepooling dc (not used in baseline)
                         << "0" << "," // write heuristics dc (not used in baseline)
                         << "0" << "," // write completion dc (not used in baseline)
                         << avg_distance_computations[2]; // write original search dc
            }
            csv_file << std::endl;


            // print the results for the [current configuration and budget] to the console
            if(each_config.cache_ptr){ // current configuration is NOT the original HNSW search === use the optimizations
                std::cout << "    Average Recall@10: " << avg_recall << std::endl;
                std::cout << "    Average Total Distance Computations: " << avg_distance_computations[0] << std::endl;
                std::cout << "      Average Distance Computations Used for Finding GLEP: " << avg_distance_computations[1] << std::endl;
                std::cout << "      Average Distance Computations Used for Prepooling: " << avg_distance_computations[3] << std::endl;
                std::cout << "      Average Distance Computations Used for Heuristics Stage: " << avg_distance_computations[4] << std::endl;
                std::cout << "      Average Distance Computations Used for Completion Stage: " << avg_distance_computations[5] << std::endl;
            }
            else{ // current configuration is original HNSW search
                std::cout << "    Average Recall@10: " << avg_recall << std::endl;
                std::cout << "    Average Total Distance Computations: " << avg_distance_computations[0] << std::endl;
                std::cout << "      Average Distance Computations Used for Finding GLEP: " << avg_distance_computations[1] << std::endl;
                std::cout << "      Average Distance Computations Used for Original HNSW Search: " << avg_distance_computations[2] << std::endl;
            }

            AHNSW.resetTracker(); // reset the tracker for the next budget value


        } // end of looping through all the Budgets
        
        
        std::cout << "========================================================================================" << std::endl; // separator between configurations



    } // end of looping through all the Configurations
    std::cout << "You have completed benchmarking the Augmented HNSW Index" << std::endl;
    csv_file.close(); // close the CSV file

    delete cache_ptr;



    return 0;
    

} // end of main() function



