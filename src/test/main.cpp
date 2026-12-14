// AMReX includes
#include "AMReX_Box.H"
#include "AMReX_CoordSys.H"
#include "AMReX_Geometry.H"
#include "AMReX_RealBox.H"
#include <AMReX.H>
#include <AMReX_Print.H>

// TreESaP includes
#include "integrators/HookManager.hpp"
#include "integrators/SingleLevelEulerIntegrator.hpp"
#include "integrators/SingleLevelRK4Integrator.hpp"
#include "pde-model/ABLPDEModel.hpp"
#include "pde-model/PDEModel.hpp"
#include "pde-model/boundary-conditions/DirichletBC.hpp"
#include "pde-model/initial-conditions/ConstInit.hpp"
#include "pde-model/initial-conditions/FunctionInit.hpp"
#include "pde-model/rhs-decorators/ABLDecorator.hpp"
#include "pde-model/rhs-decorators/NoOpRHS.hpp"
#include "tensor/named_tensors.hpp"
#include "tensor/tensor_operations.hpp"
#include "util/IndexArray.hpp"
#include "util/ScopedTimer.hpp"

// our files
#include "WaveEqnRHS.hpp"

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
    amrex::Real dx = geom.CellSize(0);
    amrex::Real dt = std::sqrt(8.0) * dx; // we will use RK4, which at ngrow = 1 has this as a CFL bound
    RHSType rhs;                          // RHS of the bulk PDE, without ABL terms
    InitType init({"exp(-(x^2 + y^2 + z^2)/0.1^2)", "0.0", "0.0", "0.0"}); // functions used to initialise fields
    BCType bc{0.0, 0.0, 0.0, 0.0};                                         // boundary values set to 0
    ModelType model({"phi", "u_0", "u_1", "u_2"}, std::move(geom), dt, std::move(rhs), std::move(init), std::move(bc));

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
    amrex::Real dx = geom.CellSize(0);
    amrex::Real dt = std::sqrt(8.0) * dx; // we will use RK4, which at ngrow = 1 has this as a CFL bound
    RHSType rhs;                          // RHS of the bulk PDE, without ABL terms
    InitType init({"exp(-(x^2 + y^2 + z^2)/0.1^2)", "0.0", "0.0", "0.0"}); // functions used to initialise fields
    BCType bc{0.0, 0.0, 0.0, 0.0};                                         // boundary values set to 0
    ModelType model({"phi", "u_0", "u_1", "u_2"}, std::move(geom), dt, std::move(rhs), std::move(init), std::move(bc));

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

void testHooks() {
    using RHSType = treesap::NoOpRHS<1, 1>;
    using InitType = treesap::ConstInit<RHSType::ncomp>;
    using ModelType = treesap::PDEModel<RHSType, InitType>;

    amrex::Box dom_index({0, 0, 0}, {63, 63, 63});
    amrex::RealBox dom_coords({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0});
    int is_per[] = {0, 0, 0};
    amrex::Geometry geom(dom_index, &dom_coords, amrex::CoordSys::cartesian, is_per);

    RHSType rhs{};
    InitType init{0.0};
    ModelType model({"f"}, geom, 0.1, std::move(rhs), std::move(init));

    treesap::SingleLevelRK4Integrator<ModelType> integrator(model, {64, 64, 64});

    integrator.registerHook(treesap::HookManager::StepSchedule(1, 0, 10), [&]() {
        amrex::AllPrint() << "1: StepSchedule(1, 0, 10) - step " << integrator.get_steps() << std::endl;
    });
    integrator.registerHook(treesap::HookManager::StepSchedule(2, 5, 10), [&]() {
        amrex::AllPrint() << "2: StepSchedule(2, 5, 10) - step " << integrator.get_steps() << std::endl;
    });

    integrator.registerHook(treesap::HookManager::TimeSchedule(1.0, 0.0, 5.1), [&]() {
        amrex::AllPrint() << "3: TimeSchedule(1.0, 0, 5.1) - time " << integrator.get_time() << std::endl;
    });
    integrator.registerHook(treesap::HookManager::TimeSchedule(2.0, 5.0, 10.1), [&]() {
        amrex::AllPrint() << "4: TimeSchedule(2.0, 5.0, 10.1) - time " << integrator.get_time() << std::endl;
    });

    integrator.initialise();
    for (size_t i = 0; i < 200; ++i) {
        integrator.step();
    }
}

void testIndexArrayStructuredBindings() {
    treesap::IndexArray<3> arr{1, 2, 3};
    auto [a, b, c] = arr;
    amrex::Print() << a << ", " << b << ", " << c << std::endl;

    auto [d, e, f] = treesap::IndexArray<3>{4, 5, 6};
    amrex::Print() << d << ", " << e << ", " << f << std::endl;
}

int main(int argc, char** argv) {
    amrex::Initialize(argc, argv);
    {
        testIndexArrayStructuredBindings();
        testHooks();
        testSingleLevelEuler();
        testSingleLevelRK4();
    }
    amrex::Finalize();
}