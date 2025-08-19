// ------------------------------------------------------
   // buildSaveIndex.cxx

   // This file is used to build and save an HNSW index
// ------------------------------------------------------

#include <iostream>
#include <vector>
#include <cmath>
#include "baseHNSW.hpp" 
#include "Loaders/fvec_loader.hpp"




int main(){ // start of main() function
               // this is where all the action occurs

        
        std::cout << "==== Building and Saving an HNSW Index Using GIST1M's Base Points ====" << std::endl; // print a header

                                                                             /* Load */

        // Define the paths
        const std::string base_path = "Datasets/gist1M/gist_base.fvecs";
        const std::string index_save_path = "hnswIndex_gist1M.hnsw";
        const int num_base_points = 1000000; // GIST1M has 1,000,000 base points

        
        // Load the base points
        std::cout << "Loading the GIST1M base points ..." << std::endl;
        FvecLoader base_loader(base_path);
        std::vector<Point> base_points_container; // a container to store the base points
        Point p;

        while(base_loader.next(p) && (int)base_points_container.size() < num_base_points) {
            base_points_container.push_back(p);
            if (base_points_container.size() % 100000 == 0) { // printing progress every 100,000 points
                std::cout << "Loaded " << base_points_container.size() << " points" << std::endl;
            }
        }

        std::cout << "Total loaded: " << base_points_container.size() << " base points" << std::endl;
        
        

                                                                            /* Initialize and build the HNSW index  */

        std::cout << "Initializing and Building the HNSW index..." << std::endl;

        // Parameters to initialize the HNSW index
           // Parameters are chosen by the user
        int M = 32;
        int Mmax = 32;
        int Mmax0 = 64;
        int ef_construction = 500;
        double mL = 1.0 / std::log(2.0);

        BaseHNSW hnsw_index(M, Mmax, Mmax0, ef_construction, mL); // initialize the HNSW index
        
        // Insert all base points into the HNSW index
        for(size_t i = 0; i < base_points_container.size(); ++i){
            hnsw_index.insert(base_points_container[i]); // insertion of base points into the HNSW index
            if((i+1)% 100000 == 0){ // progress printer for every 100,000 base points inserted
                std::cout << "Inserted " << (i+1) << " base points" << std::endl;
            }
        }


                                                                            /* Save the index */
        
        
        std::cout << "Saving the completed index to " << index_save_path << "..." << std::endl;

        hnsw_index.saveIndex(index_save_path); // saving the index to a file







        std::cout << "Success! Index built and saved successfully" << std::endl;
        return 0;


} // end of main() function









