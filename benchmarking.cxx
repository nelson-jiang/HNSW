// ------------------------------------------------------
    // benchmarking.cxx

    // This file is used to benchmark the HNSW index
// ------------------------------------------------------


/* put includes here */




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

    

    std::cout << "Loading pre-built index and cache..." << std::endl;

    AugmentedHNSW AHNSW(0,0,0,0,0.0); // instantiate an AugmentedHNSW object with dummy parameters --- the parameters will be overriden by the loadIndex() method
    AHNSW.loadIndex("hnswIndex_gist1M.hnsw"); // load the prebuilt Index into the AugmentedHNSW instance

    std::multimap<int, StoredResults>* cache_ptr = loadCache("cache_gist1M.cache"); // load the prebuilt cache into the cache ptr
    

    

    
 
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






    /* 

      Load in the ground truths
    
    */




    const std::string results_path = ... ; // Augmented_HNSW/Benchmarks/1Results/ 






    std::cout << "Benchmarking the Augmented HNSW Index..." << std::endl;


    std::vector<Configs> all_configs = { // a container to store all the configuration instances to test --- there are exactly FIVE
        
        Configs(nullptr, "", ""); // the original HNSW search baseline
        Configs(cache_ptr, "TRI", "SIMPLE"), // the Augmented Search with the TRI heuristic and SIMPLE completion
        Configs(cache_ptr, "TRI", "BEAM"), // the Augmented Search with the TRI heuristic and BEAM completion
        Configs(cache_ptr, "OVERLAP", "SIMPLE"), // the Augmented Search with the OVERLAP heuristic and SIMPLE completion
        Configs(cache_ptr, "OVERLAP", "BEAM"), // the Augmented Search with the OVERLAP heuristic and BEAM completion
    } ;
    
    for(Configs each_config : all_configs){ // loop through all the Configurations
                                                                
        
        std::cout << "Configuration: "; 
        if(each_config.cache_ptr){std::cout << "Cache ";} else{ std::cout << "No Cache ";}
        std::cout << "+ " << each_config.heuristic << " + " << each_config.completion << std::endl;
        



        std::vector<int> budgets = {...}; // the Budgets to use for the Augmented Search

        for(int each_budget : budgets){ // loop through all the Budgets
            
            std::cout << "  Using Budget: " << each_budget << std::endl;


            for(int i = 0; i < testing_points_container.size(); ++i){ // loop through all the Testing points
                
                
                SearchResults search_results = AHNSW.searchKNNAugmented(...); // do the Augmented Search

                std::vector<int> kNN = search_results.neighbors_ids; // grab the kNN for the current testing point
                
                   
                
                // compare the gotten kNN with the ground truth kNN
                    // get the recall for the current testing point

                
        
            } // end of looping through all the Testing points
            
            std::vector<double> avg_distance_computations = AHNSW.getAvgDistanceComputations();  // get the average total distance computations for the current configuration and budget
                                                                                                      // get the average distance computations BREAKDOWN for the current configuration and budget
            
            // get the average recall@k for the current configuration and budget
            
            
            // write the results for the current config and budget to some file and put the file into the results path


            // print the results for the current configuration and budget to the console
            if(/* current configuration is not original HNSW search*/){ // current configuration is NOT the original HNSW search === use the optimizations
                std::cout << "    Average Recall@k: " << /* average recall@k */ << std::endl;
                std::cout << "    Average Total Distance Computations: " << avg_distance_computations[0] << std::endl;
                std::cout << "      Average Distance Computations Used for Finding GLEP: " << avg_distance_computations[1] << std::endl;
                std::cout << "      Average Distance Computations Used for Prepooling: " << avg_distance_computations[3] << std::endl;
                std::cout << "      Average Distance Computations Used for Heuristics Stage: " << avg_distance_computations[4] << std::endl;
                std::cout << "      Average Distance Computations Used for Completion Stage: " << avg_distance_computations[5] << std::endl;
            }
            else{ // current configuration is original HNSW search
                std::cout << "    Average Recall@k: " << /* average recall@k */ << std::endl;
                std::cout << "    Average Total Distance Computations: " << avg_distance_computations[0] << std::endl;
                std::cout << "      Average Distance Computations Used for Finding GLEP: " << avg_distance_computations[1] << std::endl;
                std::cout << "      Average Distance Computations Used for Original HNSW Search: " << avg_distance_computations[2] << std::endl;
            }

            AHNSW.resetTracker(); // reset the tracker for the next budget value


        } // end of looping through all the Budgets
        
        
        std::cout << "===================================================================================" << std::endl; // separator between configurations



    } // end of looping through all the Configurations
    std::cout << "You have completed benchmarking the Augmented HNSW Index" << std::endl;

    







    std::cout << "Generating plot and visual analysis of the benchmarked results..." << std::endl;





    /*
         // look at the written file in the results path
         
         // generate the plot and visual analysis of the results

         // using Python scripts
      
    
    */

    








    std::cout << "Success! You have generated the plot and visual analysis of the benchmarked results" << std::endl;
    return 0;

} // end of main() function