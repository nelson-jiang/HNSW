#pragma once
// -----------------------------------------------------------------------------
// beam_search_strategy.hpp
// -----------------------------------------------------------------------------

/* put includes here*/


class BeamSearchStrategy : public CompletionStrategyBase { // start of class BeamSearchStrategy declaration

    public:

        BeamSearchStrategy() = default; // default constructor

        std::vector<int> complete(std::vector<std::pair<int,double>>& post_heuristics_candidates, const Point& q, int k, int ef, int budget, AugmentedHNSW* const ahnsw) override;


};  // end of class BeamSearchStrategy declaration


