#include "originalHNSW.hpp"



			
std::vector<int> OriginalHNSW::searchKNN(const Point &q, int k, int ef){ // searchKNN(.) method definition
                                                                           // Algorithm5
            
            if(global_ep < 0){throw std::logic_error("searchKNN(.) called on an empty HNSW index");} // error guard                                                      

            std::vector<int> W;
            int ep = global_ep; // ep takes on the entry point of the entire HNSW graph
            int L = nodes[ep].level; // L takes on the top layer of the HNSW graph
            
            // KEY: searching in HNSW is insertion with q's layer being 0
            
            // Greedy search from top layer down to layer1 with ef=1
            // Phase 1
            for(int lc = L; lc >= 1; --lc){
                W = searchLayer(q,ep,1,lc);
                ep = getNearest(q,W);
            }
            
            // Full search on the ground layer
            // Phase2
            W = searchLayer(q,ep,ef,0);
            
        
            // out of all the nodes in W, return topK closest nodes to q
            std::sort(W.begin(), W.end(), [&](int a, int b){ return distance(q,nodes[a].data) < distance(q, nodes[b].data);}); // sort all nodes in W based on distance of each node to q
            if((int)W.size() > k) { W.resize(k);}
            return W;

} // end of OriginalHNSW's searchKNN method definition
			
			
		
		
		
		
			











