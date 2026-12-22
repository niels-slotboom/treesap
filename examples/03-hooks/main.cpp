// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

// AMReX includes
#include <AMReX.H>
#include <AMReX_CoordSys.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_Print.H>

// TreESaP includes
#include <integrators/HookManager.hpp>
#include <integrators/SingleLevelRK4Integrator.hpp>
#include <pde-model/PDEModel.hpp>
#include <pde-model/initial-conditions/FunctionInit.hpp>
#include <stencil/tensor_stencil.hpp>
#include <tensor/tensor_operations.hpp>
#include <util/ScopedTimer.hpp>
#include <util/static_for.hpp>

// our files
#include "PseudoWaveEqnRHS.hpp"
#include "aliases.hpp"

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        // set up domain geometry
        amrex::Box dom_index({0, 0, 0}, {256, 256, 256});
        amrex::RealBox dom_coord({-2.0, -2.0, -2.0}, {2.0, 2.0, 2.0});
        int is_per[] = {1, 1, 1};
        amrex::Geometry geom(dom_index, &dom_coord, amrex::CoordSys::cartesian, is_per);

        // timestep CFL bound parameters
        amrex::Real cfl_factor = 4.0 / 3.0;
        cfl_factor *= 0.7;    // safety factor
        int cfl_exponent = 1; // hyperbolic PDE
        constexpr int ngrow = 1;

        // set up types for PDE model
        using RHSType = sim::PseudoWaveEqnRHS<ngrow>;
        using InitType = treesap::FunctionInit<RHSType::ncomp>;
        using ModelType = treesap::PDEModel<RHSType, InitType>;

        // set up functors and model instances
        RHSType rhs;
        InitType init({
            // divergence-free initial data
            " y * exp(-(x*x + y*y + z*z) / 0.3^2)", // u_x
            "-x * exp(-(x*x + y*y + z*z) / 0.3^2)", // u_y
            "0.0",                                  // u_z
            "0.0",                                  // v_x
            "0.0",                                  // v_y
            "0.0"                                   // v_z
        });
        ModelType model({"u_x", "u_y", "u_z", "v_x", "v_y", "v_z"}, geom, cfl_factor, cfl_exponent, std::move(rhs),
                        std::move(init));

        // --- set up integrator ---
        treesap::SingleLevelRK4Integrator<ModelType> integrator(model, {64, 64, 64});

        // registering a hook for periodic diagnostics
        amrex::MultiFab scratch = integrator.make_scratch_multifab(2);
        integrator.registerHook(treesap::HookManager::TimeSchedule{0.2}, [&]() {
            // set up context
            auto geom = model.get_geometry();
            auto geom_data = geom.data();
            const auto& state = integrator.get_state(true);

            amrex::GpuArray<amrex::Real, 3> dx = geom.CellSizeArray();
            amrex::GpuArray<amrex::Real, 3> lo = geom.ProbLoArray();

            auto init = model.get_init();

            // compute relevant grid quantities
            for (amrex::MFIter mfi(scratch); mfi.isValid(); ++mfi) {
                auto box = mfi.validbox();
                const amrex::Array4<const amrex::Real>& state_arr = state.array(mfi);
                const amrex::Array4<amrex::Real>& scratch_arr = scratch.array(mfi);
                amrex::ParallelFor(box, [=](int i, int j, int k) {
                    using namespace treesap;
                    using namespace tensor;
                    using namespace stencil;

                    amrex::IntVect idx{i, j, k};

                    // create aliases and load
                    sim::UAliasType u_alias{{state_arr}};
                    sim::UAliasType::Temporary u = u_alias.load(idx);

                    // compute cell center coordinates
                    auto domain = geom_data.Domain();
                    amrex::Real x = lo[0] + (i - domain.smallEnd(0) + 0.5) * dx[0];
                    amrex::Real y = lo[1] + (j - domain.smallEnd(1) + 0.5) * dx[1];
                    amrex::Real z = lo[2] + (k - domain.smallEnd(2) + 0.5) * dx[2];

                    // evaluate difference to initial data and store its square to scratch_arr(0)
                    sim::UAliasType::Temporary diff{};
                    static_for<3>([&]<int a>() {
                        diff({a}) = u({a}) - init.template operator()<u_alias.restore_absolute(a)[0]>(x, y, z);
                    });
                    scratch_arr(idx, 0) = contract([&]<int a>() { return diff({a}) * diff({a}); });

                    // compute divergence and store its square to scratch_arr(1)
                    amrex::Real temp =
                        contract([&]<int a>() { return derivative<1, {a}, ngrow>(u_alias, {a}, idx, geom_data); });
                    scratch_arr(idx, 1) = temp * temp;
                });
            }
            // integrate grid quantities over domain and evaluate norms
            amrex::Real cell_volume = geom.CellSize(0) * geom.CellSize(1) * geom.CellSize(2);
            amrex::Real norm_l2_diff = std::sqrt(scratch.sum(0) * cell_volume);
            amrex::Real norm_l2_divergence = std::sqrt(scratch.sum(1) * cell_volume);

            // print diagnostics
            amrex::Print() << "step = " << integrator.get_steps() << ", t = " << integrator.get_time()
                           << ", ||u-u0||_L² = " << norm_l2_diff << ", ||div(u)||_L² = " << norm_l2_divergence
                           << std::endl;
        });

        // --- initialise, and run simulation loop ---
        integrator.initialise();
        while (integrator.get_time() < 4.0) {
            integrator.step();
        }

        treesap::ScopedTimer::printOverview();
    }
    amrex::Finalize();
}