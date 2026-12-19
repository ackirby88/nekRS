#if !defined(nekrs_RANSktau_hpp_)
#define nekrs_RANSktau_hpp_

#include "nrs.hpp"
#include "nekInterfaceAdapter.hpp"

namespace RANSktau
{
void buildKernel(occa::properties kernelInfo);
void updateSourceTerms();
// wallIDs: boundaries that are walls too, besides those of type zeroDirichlet (for the wall
// distance of the SST models), for instance a moving wall of type udfDirichlet
void setup(int startFieldIndex, std::string model = "KTAU", const std::vector<int> &wallIDs = {});
void updateProperties();
const deviceMemory<dfloat> o_mue_t();
}

#endif
