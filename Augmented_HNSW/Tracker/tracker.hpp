#pragma once
#include <vector>


class Tracker{ // start of Tracker class declaration

    public: 

        Tracker();

        double getAvgDistanceComputations();
        
        void addSearchStatistic(int zzd_dc, int gl_dc, int prepooling_dc, int heuristic_dc, int completion_dc);

        std::vector<double> getStatistic(); 


        void reset();


    private:
        
        int n; // the number of past queries

        double avg_zzd_dc;
        double avg_gl_dc;
        double avg_prepooling_dc;
        double avg_heuristic_dc;
        double avg_completion_dc;


}; // end of Tracker class declaration



