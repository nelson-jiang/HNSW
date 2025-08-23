#include "tracker.hpp"
#include <vector>




Tracker::Tracker() : n(0), avg_zzd_dc(0), avg_gl_dc(0), avg_prepooling_dc(0), avg_heuristic_dc(0), avg_completion_dc(0){} // Tracker's Constructor

double Tracker::getAvgDistanceComputations(){return avg_zzd_dc + avg_prepooling_dc + avg_gl_dc + avg_heuristic_dc + avg_completion_dc;}

void Tracker::addSearchStatistic(int zzd_dc, int gl_dc, int prepooling_dc, int heuristic_dc, int completion_dc){ // start of addSearchStatistic(.) method defn.
     
                                                           /* This is tracking a RUNNING average */

        n++; // increment the number of past queries

        avg_zzd_dc = (avg_zzd_dc * (n-1) + zzd_dc) / n; // get the old sum, plus the new value then divide by new total
        avg_gl_dc = (avg_gl_dc * (n-1) + gl_dc) / n;
        avg_prepooling_dc = (avg_prepooling_dc * (n-1) + prepooling_dc) / n;
        avg_heuristic_dc = (avg_heuristic_dc * (n-1) + heuristic_dc) / n;
        avg_completion_dc = (avg_completion_dc * (n-1) + completion_dc) / n;

} // end of addSearchStatistic(.) method defn.

std::vector<double> Tracker::getStatistic(){return {getAvgDistanceComputations(), avg_zzd_dc, avg_gl_dc, avg_prepooling_dc, avg_heuristic_dc, avg_completion_dc};}


      
void Tracker::reset(){n = 0; avg_zzd_dc = 0; avg_gl_dc = 0; avg_prepooling_dc = 0; avg_heuristic_dc = 0; avg_completion_dc = 0;}



