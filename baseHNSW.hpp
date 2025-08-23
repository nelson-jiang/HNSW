#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using Point = std::vector<float>; // public alias for a d-dimensional vector

class BaseHNSW{ // start of BaseHNSW class declaration
 
    public:
        
        /* Declarations of Public methods of BaseHNSW */
        BaseHNSW(int M, int Mmax, int Mmax0, int efC, double mL);

        void insert(const Point &q); 
        virtual std::vector<int> searchKNN(const Point &q, int k, int ef); // MARK AS VIRTUAL SO CHILD CLASSES CAN OVERRIDE                                             
        const Point& pointGetter(int pointID) const;

        void saveIndex(const std::string& filename) const;
        void loadIndex(const std::string& filename);

        double distance(const Point &a, const Point &b);




    protected:
        
        struct Node{ // start of Node struct definition
            
            /* Attributes of Node */
            Point data;
            int level;
            std::vector<std::vector<int>> neighbors;

            Node(const Point& d, int l) : data(d), level(l), neighbors(static_cast<std::size_t>(l+1)){} // Node constructor
        }; // end of Node struct definition
            


        /* Attributes of BaseHNSW */
		int M; // target number of connections per node (aka per insertion)
		int Mmax; // maximum number of connections per non-ground layer node
		int Mmax0; // maximum number of connections per ground layer node
		int efConstruction; // ef parameter during insertion
		double mL; // level normalization
		int global_ep; // global entry point id
		int max_level; // current maximum layer index
		std::vector<Node> nodes; // all nodes in the HNSW structure ---- The heart of the HNSW structure

		// RNG for level selection
		std::mt19937 rng{std::random_device{}()};
		std::uniform_real_distribution<double> uniform_dist{std::numeric_limits<double>::min(),1.0};



        /* Declarations of Protected methods of BaseHNSW */
        std::vector<int> searchLayer(const Point &q, int ep, int ef, int lc);
        std::vector<int> selectNeighborsSimple(const Point &q, const std::vector<int> &C, int M);
        std::vector<int> selectNeighborsHeuristic(const Point &q, const std::vector<int> &C, int M, int lc, bool extendCandidates, bool keepPrunedConnections);
        int getNearest(const Point &q, const std::vector<int>& W); 


}; // end of BaseHNSW class declaration







