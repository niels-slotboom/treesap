// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief See @ref example-01-wave-equation for details on this example.
 */

// AMReX includes
#include <AMReX.H>
#include <AMReX_Box.H>
#include <AMReX_CoordSys.H>
#include <AMReX_Geometry.H>
#include <AMReX_RealBox.H>

// TreESaP includes
#include <integrators/SingleLevelRK4Integrator.hpp>
#include <pde-model/PDEModel.hpp>
#include <pde-model/boundary-conditions/DirichletBC.hpp>
#include <pde-model/initial-conditions/FunctionInit.hpp>
#include <util/ScopedTimer.hpp>

// our files
#include "WaveEqnRHS.hpp"

int main(int argc, char** argv) {
    amrex::Initialize(argc, argv);
    {
        // --- set up the domain of the problem ---
        amrex::Box index_range{{0, 0, 0}, {255, 255, 255}};              // 256³ resolution
        amrex::RealBox coord_range{{-2.0, -2.0, -2.0}, {2.0, 2.0, 2.0}}; // coordinate domain [-2,2]³
        int is_per[] = {0, 0, 0};                                        // no periodic boundaries
        amrex::Geometry geom(index_range, &coord_range, amrex::CoordSys::cartesian, is_per);

        // --- simulation parameters ---
        constexpr int ngrow = 1;
        amrex::Real cfl_factor = std::sqrt(8.0 / 3.0); // CFL factor for RK4 and ngrow = 1 RHS.
        int cfl_exponent = 1;                          // for hyperbolic PDE.

        // --- define types for the PDE model ---
        using RHSType = WaveEqnRHS<ngrow>;                      // our custom wave equation RHS implementation
        using InitType = treesap::FunctionInit<RHSType::ncomp>; // initialisation with function expressions in strings;
                                                                // RHS dictates ncomp
        using BCType = treesap::DirichletBC<RHSType::ncomp,
                                            RHSType::ngrow>; // Dirichlet boundaries with RHS-dictated ncomp and ngrow
        using ModelType = treesap::PDEModel<RHSType, InitType, BCType>;

        // --- instantiate PDE model ---
        RHSType rhs{};                                                         // RHS of the PDE
        InitType init({"exp(-(x^2 + y^2 + z^2)/0.1^2)", "0.0", "0.0", "0.0"}); // functions used to initialise fields
        BCType bc{0.0, 0.0, 0.0, 0.0};                                         // boundary values set to 0
        ModelType model({"phi", "u_0", "u_1", "u_2"}, std::move(geom), cfl_factor, cfl_exponent, std::move(rhs),
                        std::move(init), std::move(bc));

        // --- set up integrator ---
        treesap::SingleLevelRK4Integrator<ModelType> integrator(std::move(model), {128, 128, 128});
        integrator.initialise(); // populate initial field values
        integrator.configureExporter("raw/wave_eqn",
                                     2);      // configure exports to happen every 2 steps,
                                              // with plotfiles being saved to ./raw/wave_eqn*
        treesap::ScopedTimer::enabled = true; // enable simple profiling

        // --- run integration loop ---
        for (size_t step = 0; step <= 70; ++step) {
            integrator.step();
        }

        // --- print profiling overview ---
        if (treesap::ScopedTimer::enabled) {
            treesap::ScopedTimer::printOverview();
        }
    }
    amrex::Finalize();
}