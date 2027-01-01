// AMReX includes

#include <AMReX.H>

// Test file includes
#include "testHooks.hpp"
#include "testMultiLevelIntegrator.hpp"
#include "testSingleLevel.hpp"

int main(int argc, char** argv) {
    amrex::Initialize(argc, argv);
    {
        testMultiLevelIntegrator();
        testHooks();
        testSingleLevelEuler();
        testSingleLevelRK4();
    }
    amrex::Finalize();
}