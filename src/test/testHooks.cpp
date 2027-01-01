#include "AMReX_Box.H"
#include "AMReX_CoordSys.H"
#include "AMReX_Geometry.H"
#include "AMReX_RealBox.H"

#include "integrators/SingleLevelRK4Integrator.hpp"
#include "pde-model/PDEModel.hpp"
#include "pde-model/initial-conditions/ConstInit.hpp"
#include "pde-model/rhs-decorators/NoOpRHS.hpp"

void testHooks() {
    using RHSType = treesap::NoOpRHS<1, 1>;
    using InitType = treesap::ConstInit<RHSType::ncomp>;
    using ModelType = treesap::PDEModel<RHSType, InitType>;

    amrex::Box dom_index({0, 0, 0}, {1, 1, 1});
    amrex::RealBox dom_coords({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0});
    int is_per[] = {0, 0, 0};
    amrex::Geometry geom(dom_index, &dom_coords, amrex::CoordSys::cartesian, is_per);

    RHSType rhs{};
    InitType init{0.0};
    ModelType model({"f"}, geom, 0.1, 1, std::move(rhs), std::move(init));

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
    std::cout << "testHooks() done." << std::endl;
}
