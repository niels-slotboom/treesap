// our files
#include "WaveEqnRHS.hpp"
#include "integrators/SingleLevelEulerIntegrator.hpp"
#include "integrators/SingleLevelRK4Integrator.hpp"
#include "pde-model/PDEModel.hpp"
#include "pde-model/boundary-conditions/DirichletBC.hpp"
#include "pde-model/initial-conditions/FunctionInit.hpp"
#include "util/ScopedTimer.hpp"

void testSingleLevelEuler() {
    // --- set up the domain of the problem ---
    amrex::Box index_range{{0, 0, 0}, {256, 256, 256}};              // 256³ resolution
    amrex::RealBox coord_range{{-2.0, -2.0, -2.0}, {2.0, 2.0, 2.0}}; // coordinate domain [-2,2]³
    int is_per[] = {0, 0, 0};                                        // no periodic boundaries
    amrex::Geometry geom(index_range, &coord_range, amrex::CoordSys::cartesian, is_per);

    // --- simulation parameters ---
    constexpr int ngrow = 1;

    // --- define types for the PDE model ---
    using RHSType = WaveEqnRHS<ngrow>;                      // our custom wave equation RHS implementation
    using InitType = treesap::FunctionInit<RHSType::ncomp>; // initialisation with function expressions in strings;
                                                            // RHS dictates ncomp
    using BCType = treesap::DirichletBC<RHSType::ncomp,
                                        RHSType::ngrow>; // Dirichlet boundaries with RHS-dictated ncomp and ngrow
    using ModelType = treesap::PDEModel<RHSType, InitType, BCType>;

    // --- instantiate PDE model ---
    RHSType rhs;                                                           // RHS of the bulk PDE, without ABL terms
    InitType init({"exp(-(x^2 + y^2 + z^2)/0.1^2)", "0.0", "0.0", "0.0"}); // functions used to initialise fields
    BCType bc{0.0, 0.0, 0.0, 0.0};                                         // boundary values set to 0
    ModelType model({"phi", "u_0", "u_1", "u_2"}, std::move(geom), std::sqrt(8.0), 1, std::move(rhs), std::move(init),
                    std::move(bc));

    // --- set up integrator ---
    treesap::SingleLevelEulerIntegrator integrator(std::move(model), {128, 128, 128});
    integrator.initialise(); // populate initial field values
    integrator.configureExporter("raw/wave_eqn",
                                 20);     // configure exports to happen every 20 steps,
                                          // with plotfiles being saved to ./raw/wave_eqn*
    treesap::ScopedTimer::enabled = true; // enable simple profiling

    // --- run integration loop ---
    for (size_t step = 0; step <= 1000; ++step) {
        integrator.step();
    }
}

void testSingleLevelRK4() {

    // --- set up the domain of the problem ---
    amrex::Box index_range{{0, 0, 0}, {256, 256, 256}};              // 256³ resolution
    amrex::RealBox coord_range{{-2.0, -2.0, -2.0}, {2.0, 2.0, 2.0}}; // coordinate domain [-2,2]³
    int is_per[] = {0, 0, 0};                                        // no periodic boundaries
    amrex::Geometry geom(index_range, &coord_range, amrex::CoordSys::cartesian, is_per);

    // --- simulation parameters ---
    constexpr int ngrow = 1;

    // --- define types for the PDE model ---
    using RHSType = WaveEqnRHS<ngrow>;                      // our custom wave equation RHS implementation
    using InitType = treesap::FunctionInit<RHSType::ncomp>; // initialisation with function expressions in strings;
                                                            // RHS dictates ncomp
    using BCType = treesap::DirichletBC<RHSType::ncomp,
                                        RHSType::ngrow>; // Dirichlet boundaries with RHS-dictated ncomp and ngrow
    using ModelType = treesap::PDEModel<RHSType, InitType, BCType>;

    // --- instantiate PDE model ---
    RHSType rhs;                                                           // RHS of the bulk PDE, without ABL terms
    InitType init({"exp(-(x^2 + y^2 + z^2)/0.1^2)", "0.0", "0.0", "0.0"}); // functions used to initialise fields
    BCType bc{0.0, 0.0, 0.0, 0.0};                                         // boundary values set to 0
    ModelType model({"phi", "u_0", "u_1", "u_2"}, std::move(geom), std::sqrt(8.0), 1, std::move(rhs), std::move(init),
                    std::move(bc));

    // --- set up integrator ---
    treesap::SingleLevelRK4Integrator integrator(std::move(model), {128, 128, 128});
    integrator.initialise(); // populate initial field values
    integrator.configureExporter("raw/wave_eqn",
                                 20);     // configure exports to happen every 20 steps,
                                          // with plotfiles being saved to ./raw/wave_eqn*
    treesap::ScopedTimer::enabled = true; // enable simple profiling

    // --- run integration loop ---
    for (size_t step = 0; step <= 1000; ++step) {
        integrator.step();
    }
}