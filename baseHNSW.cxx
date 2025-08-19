#include "baseHNSW.hpp"
#include <fstream>


/* Public method definitions of BaseHNSW */
BaseHNSW::BaseHNSW(int M, int Mmax, int Mmax0, int efC, double mL) : M(M), Mmax(Mmax), Mmax0(Mmax0), efConstruction(efC), mL(mL), global_ep(-1),max_level(-1) {} // BaseHNSW's Constructor

void BaseHNSW::insert(const Point& q){ // insert(.) method definition
                                       // Algorithm1

            // generate random level l for the new element (element to be inserted)
            double r = uniform_dist(rng);
            int l = (int)std::floor(-std::log(r)*mL);


            int id = (int)nodes.size(); // ID of the new node is its index in `nodes` 
                    // `nodes` is a vector holding all of the nodes. 
                        // `nodes` is an attribute of HNSW
            nodes.emplace_back(q,l); // construct a new node and put it into the vector called 'nodes'


            // Only do this for the first insertion ---- initialize entry point
            if(global_ep < 0){ // global_ep is initialized to -1 so if it's still -1 then that means we're at our first insertion
                       global_ep = id; // set first inserted node as entry point of the entire HNSW graph
                       max_level = l; // set l to be highest layer of the HNSW 
            }


            int ep = global_ep; // current entry point
            int L = max_level; // highest layer in the graph

            // Phase 1: search down from the top layer to layer (l+1) with ef=1
            // express search
            for(int lc = L; lc > l; --lc){
            std::vector<int> W = searchLayer(q, ep, 1, lc); // W is a list containing the IDs of the nearest nodes to q that live on this current layer
            ep = getNearest(q,W); // the entry point for the upcoming layer (one beneath this layer) will be the closest node to q found in this layer	                      
            }


            // Phase 2: search from layer min(L,l) down to 0 with ef=efConstruction
            // more detailed search
            for(int lc = std::min(L,l); lc >= 0; --lc){

                     std::vector<int> W = searchLayer(q, ep, efConstruction,lc);
                     std::vector<int> neighbors = selectNeighborsHeuristic(q, W, M, lc, true, lc==0); // user gets to pick which algorithm to use to choose neighbors for q
                                                                       // Algorithm3 is selectNeighborsSimple
                                                                       // Algorithm4 is selectNeighborsHeuristic


            for(int n : neighbors){ // add bidirectional links between neighbor n and you q

            nodes[id].neighbors[lc].push_back(n);
            nodes[n].neighbors[lc].push_back(id);
            }



            for(int n : neighbors){ // scan through each neighbor of q, call 'each neighbor' n, and shrink each neighbor's outward links if they exceed capacity

            auto &nConn = nodes[n].neighbors[lc]; // nConn is a vector containing n's neighbors at level lc
            int cap = (lc == 0 ? Mmax0 : Mmax); // cap (aka limit) depends on which level we're on
                                    // if we're on ground level then we have a different cap than if we're on non-ground level
            if((int)nConn.size() > cap){ // if n has too many neighbors ....
            std::vector<int> nNewConn = selectNeighborsSimple(nodes[n].data,nConn,cap); // ... we must filter some neighbors and only retain the 'best' neighbors for n
            nConn.swap(nNewConn);
            }
            }

            ep = getNearest(q,W); // out of all the good candidates you just found at layer lc, pick the best node that's closest to q and use that 'best node' as your entry point for when you drop down to the next layer
            }


            if(l > max_level){ // if newly inserted node is present at the highest level then update entry point to the entire HNSW graph object 
            global_ep = id;
            max_level = l;
            }


} // end of insert(.) method definition

std::vector<int> BaseHNSW::searchKNN(const Point& q, int k, int ef){ // searchKNN(.) method definition
                                                                     // Algorithm5    
           // THIS IS A VIRTUAL METHOD
           // THINK OF THIS AS AN EMPTY SHELL 
           // CHILD CLASSES MUST OVERRIDE THIS METHOD
           
           return {};

} // end of searchKNN method definition

const Point& BaseHNSW::pointGetter(int pointID) const{ // pointGetter definition
                                                       // so main() can actually view the data point

        if (pointID < 0 || pointID >= static_cast<int>(nodes.size())){ throw std::out_of_range("invalid node id");} // error guard

        return nodes[pointID].data; // return a Point object

} // end of pointGetter definition


void BaseHNSW::saveIndex(const std::string& filename) const{ // start of saveIndex method definition

    std::ofstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file for writing: " + filename);
    }
    
    // Write header with version and parameters
    const char* header = "HNSW";
    const int version = 1;
    file.write(header, 4);
    file.write(reinterpret_cast<const char*>(&version), sizeof(int));
    
    // Write HNSW parameters
    file.write(reinterpret_cast<const char*>(&M), sizeof(int));
    file.write(reinterpret_cast<const char*>(&Mmax), sizeof(int));
    file.write(reinterpret_cast<const char*>(&Mmax0), sizeof(int));
    file.write(reinterpret_cast<const char*>(&efConstruction), sizeof(int));
    file.write(reinterpret_cast<const char*>(&mL), sizeof(double));
    file.write(reinterpret_cast<const char*>(&global_ep), sizeof(int));
    file.write(reinterpret_cast<const char*>(&max_level), sizeof(int));
    
    // Write number of nodes
    size_t num_nodes = nodes.size();
    file.write(reinterpret_cast<const char*>(&num_nodes), sizeof(size_t));
    
    // Write each node
    for (const auto& node : nodes) {
        // Write vector dimension
        size_t dim = node.data.size();
        file.write(reinterpret_cast<const char*>(&dim), sizeof(size_t));
        
        // Write vector data
        file.write(reinterpret_cast<const char*>(node.data.data()), dim * sizeof(float));
        
        // Write level
        file.write(reinterpret_cast<const char*>(&node.level), sizeof(int));
        
        // Write neighbors for each layer
        for (int layer = 0; layer <= node.level; ++layer) {
            size_t num_neighbors = node.neighbors[layer].size();
            file.write(reinterpret_cast<const char*>(&num_neighbors), sizeof(size_t));
            file.write(reinterpret_cast<const char*>(node.neighbors[layer].data()), 
                      num_neighbors * sizeof(int));
        }
    }
    
    file.close();

} // end of saveIndex method definition


void BaseHNSW::loadIndex(const std::string& filename){ // start of loadIndex method definition

    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file for reading: " + filename);
    }
    
    // Read and verify header
    char header[5] = {0};
    file.read(header, 4);
    if (std::string(header) != "HNSW") {
        throw std::runtime_error("Invalid file format");
    }
    
    int version;
    file.read(reinterpret_cast<char*>(&version), sizeof(int));
    if (version != 1) {
        throw std::runtime_error("Unsupported version: " + std::to_string(version));
    }
    
    // Clear existing data
    nodes.clear();
    
    // Read HNSW parameters
    file.read(reinterpret_cast<char*>(&M), sizeof(int));
    file.read(reinterpret_cast<char*>(&Mmax), sizeof(int));
    file.read(reinterpret_cast<char*>(&Mmax0), sizeof(int));
    file.read(reinterpret_cast<char*>(&efConstruction), sizeof(int));
    file.read(reinterpret_cast<char*>(&mL), sizeof(double));
    file.read(reinterpret_cast<char*>(&global_ep), sizeof(int));
    file.read(reinterpret_cast<char*>(&max_level), sizeof(int));
    
    // Read number of nodes
    size_t num_nodes;
    file.read(reinterpret_cast<char*>(&num_nodes), sizeof(size_t));
    
    // Read each node
    nodes.reserve(num_nodes);
    for (size_t i = 0; i < num_nodes; ++i) {
        // Read vector dimension
        size_t dim;
        file.read(reinterpret_cast<char*>(&dim), sizeof(size_t));
        
        // Read vector data
        Point data(dim);
        file.read(reinterpret_cast<char*>(data.data()), dim * sizeof(float));
        
        // Read level
        int level;
        file.read(reinterpret_cast<char*>(&level), sizeof(int));
        
        // Create node
        nodes.emplace_back(data, level);
        
        // Read neighbors for each layer
        for (int layer = 0; layer <= level; ++layer) {
            size_t num_neighbors;
            file.read(reinterpret_cast<char*>(&num_neighbors), sizeof(size_t));
            
            nodes.back().neighbors[layer].resize(num_neighbors);
            file.read(reinterpret_cast<char*>(nodes.back().neighbors[layer].data()), 
                     num_neighbors * sizeof(int));
        }
    }
    
    file.close();
    
} // end of loadIndex method definition















/* Protected method definitions of BaseHNSW */
double BaseHNSW::distance(const Point& a, const Point& b){ // distance(.) method definition
                                                           // Euclidean distance
            double sum = 0;
            for(std::size_t i=0; i<a.size(); ++i){
                    sum += (a[i] - b[i]) * (a[i] - b[i]);
            }
            return std::sqrt(sum);

} // end of distance(.) method definition


std::vector<int> BaseHNSW::searchLayer(const Point& q, int ep, int ef, int lc){ // searchLayer(.) method definition
			
    // preliminaries
    std::unordered_set<int> visited; // track nodes we've already looked at to avoid revisits
    visited.insert(ep); // immediately mark entry point as seen 
    
    std::priority_queue<std::pair<double,int>, std::vector<std::pair<double,int>>,std::greater<>> C; // C is a candidate set (ie a min-heap ordered by distance)
                                                                            // pair is (distance to q, nodeID)
                                                                            // vector is the container
                                                                            // greater<> is the min-heap comparator
                                                                            // NOTE: we'll always pull the closest unseen candidate next
                                                                            
    std::priority_queue<std::pair<double,int>> W; // is window (aka beam) of current top-ef best results (max-heap ordered by distance)
                                        // maintain up to ef amount of closest nodes seen so far; top() is the worst of those
                                        // pair is (distance to q, nodeID)
                                        // this is our dynamic list of found nearest neighbors so far
    
    double d0 = distance(q, nodes[ep].data); // compute distance from entry point to q
    C.emplace(d0,ep); // initializations to get things started
    W.emplace(d0,ep);
    
    
    
    while(!C.empty()){ // keep expanding candidates until no promising candidates remain
        
        // take the closest unexpanded candidate
        auto [d_c, c] = C.top(); // d_c is distance from node c to q
                                 // c is the nodeID
        C.pop();
        
        // take the worst (furthest) element in our current best window (beam)
        auto [d_f, f] = W.top(); // f is the nodeID
                                 // d_f is the distance between node f and node q
                                 
        if(d_c > d_f){break;} // if the closest candidate to q is already further than our worst current best there's no way we'll find a better neighbor by expanding c
        
        // otherwise, expand node c's neighbors at layer lc
        for(int e : nodes[c].neighbors[lc]){
            
            // e is the ID of one neighbor of c on this layer
            
            if(visited.count(e)){continue;} // skip this node if we've already visited
                                            // move onto the next neighbor
                                            
            visited.insert(e); // mark e as visited
            
            double d_e = distance(q, nodes[e].data); // compute the distance from query to this neighbor e
            
            
            
            // if our 'current-best' window W isn't full yet or e is closer than the worst in W, then e is worth exploring
            
            if((int) W.size() < ef || d_e < W.top().first){
                
                C.emplace(d_e, e); // put e into the candidate set so we can expand it in the future
                
                W.emplace(d_e,e); // put e into our 'current best' window W;
                
                if((int) W.size() > ef){W.pop();} // if we exceed window capacity, ef, then remove the worst element from W
            }
        }
    }
    
    
    // extract final results from W into a simple vector of IDs
    std::vector<int> results;
    while(!W.empty()){
        results.push_back(W.top().second);
        W.pop();
    }
    return results;

} // end of searchLayer(.) method definition


std::vector<int> BaseHNSW::selectNeighborsSimple(const Point& q, const std::vector<int>& C, int M){ // selectNeighborsSimple method definition
                                                                                                   // Algorithm3																			
            // Parameters:
            // -     q is the target node
            // - 	 C is a list of candidates nodes that can be q's neighbors
            // -     M is how many neighbors q is allowed to get																		

            std::vector<int> Csorted = C;

            std::sort(Csorted.begin(), Csorted.end(), [&](int a, int b){ return distance(q, nodes[a].data) < distance(q, nodes[b].data);});
            if((int)Csorted.size() > M){Csorted.resize(M);}
            return Csorted;

} // end of selectNeighborsSimple method definition


std::vector<int> BaseHNSW::selectNeighborsHeuristic(const Point &q, const std::vector<int> &C, int M, int lc, bool extendCandidates, bool keepPrunedConnections) { // selectNeighborsHeuristic method definition
                                                                                                                                                 // Algorithm4

            /* the preliminaries */
            std::vector<int> R; // R contains final selected neighbors
                               // R for results
            std::priority_queue<std::pair<double,int>, std::vector<std::pair<double,int>>, std::greater<>> W, Wd; // W is a min heap keyed on distance(q,e)
                                                                                         //  	W is 'working set'
                                                                                        // Wd is a queue for pruned / discarded candidates
                                                                                        //  	Wd is 'working discarded'
            std::unordered_set<int> inW; // helper set to avoid duplicates in W
                                   // inW tracks which nodes are already inside of W



            for(int c : C){ // initialize W with every node c in C
                               // C is container of candidate neighbors nodes
            double d = distance(q, nodes[c].data);
            W.emplace(d,c);
            inW.insert(c);
            }


            if(extendCandidates){ // if extendCandidates is true ...

            for(int e : C){ // ... then for each e in C

            for(int eNeighbor : nodes[e].neighbors[lc]){ // ... put all of e's neighbors ... 

            if(!inW.count(eNeighbor)){

            double d2 = distance(q, nodes[eNeighbor].data);
            W.emplace(d2,eNeighbor); // ... into W, the working set
            inW.insert(eNeighbor);
            }
            }
            }
            }


            while(!W.empty() && (int)R.size() < M){ // keep looping while there's still nodes in the working set and q's has less than M outneighbors

            // out of all of W's items, extract the one that's closest to q
            auto [d_e, e] = W.top(); // d_e is the distance between q and e
                                        // e is the index of the node
            W.pop();

            // if e is closer to q compared to ANY r in R ...
            bool eCanEnterR = false;
            for(int r : R){

            if(d_e < distance(q, nodes[r].data)){
            eCanEnterR = true;
            break;
            }
            }

            // ... then put e into R
            if(eCanEnterR){ R.push_back(e);}
            else{ Wd.emplace(d_e, e);}
            }


            if(keepPrunedConnections){ // if keepPrunedConnections is activated ...

            while(!Wd.empty() && (int)R.size() < M){

            R.push_back(Wd.top().second); // ... put the best pruned nodes into our results container
            Wd.pop();
            }
            }


            return R; // return our container of confirmed neighbors of q

} // end of selectNeighborsHeuristic method definition

int BaseHNSW::getNearest(const Point& q, const std::vector<int>& W){ // getNearest method definition
                                                                 // out of all the points in W, grab the one that's closest to q

    int best = W.front();
    double bestDistance = distance(q,nodes[best].data);
    for(int v : W){
         double d = distance(q, nodes[v].data);
         if(d < bestDistance){
              bestDistance = d;
              best = v;
         }
    }
    return best; // return an index to the best point. NOT the best point itself

} // end of getNearest method definition






