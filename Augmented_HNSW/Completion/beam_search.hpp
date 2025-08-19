#pragma once
// -----------------------------------------------------------------------------
// beam_search_strategy.hpp
// -----------------------------------------------------------------------------

/* put includes here*/


class BeamSearchStrategy : public CompletionStrategyBase { // start of class BeamSearchStrategy declaration

    public:

        BeamSearchStrategy() = default; // default constructor

        std::vector<int> complete(std::vector<std::pair<int,double>>& post_heuristics_candidates, int k, int ef, int budget) override;


};  // end of class BeamSearchStrategy declaration


