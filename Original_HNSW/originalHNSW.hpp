#pragma once
#include "../baseHNSW.hpp"



class OriginalHNSW : public BaseHNSW{ // start of OriginalHNSW class definition
                                         // OriginalHNSW is a child class of BaseHNSW

	public:

	      using BaseHNSW::BaseHNSW; // inherit the Constructor from BaseHNSW
		  std::vector<int> searchKNN(const Point &q, int k, int ef) override; // searchKNN(.) method declaration
                                                                                  // so OriginalHNSW can override BaseHNSW's searchKNN(.) method

}; // end of OriginalHNSW class definition




