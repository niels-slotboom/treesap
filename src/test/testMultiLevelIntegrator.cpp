#include "amr/AMRModel.hpp"
#include "amr/error-estimators/LohnerEstimator.hpp"
#include "integrators/MultiLevelIntegrator.hpp"
#include "integrators/schemes/Euler.hpp"
#include "integrators/schemes/RK.hpp"
#include "pde-model/PDEModel.hpp"
#include "pde-model/initial-conditions/FunctionInit.hpp"
#include "pde-model/rhs-decorators/NoOpRHS.hpp"

void testMultiLevelIntegrator() {
    // set up PDE model
    amrex::Box dom_index{{0, 0, 0}, {63, 63, 63}};
    amrex::RealBox dom_coords{{-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0}};
    int is_per[] = {0, 0, 0};

    amrex::Geometry geom(dom_index, &dom_coords, amrex::CoordSys::cartesian, is_per);

    amrex::Real cfl_factor = 1.0;
    int cfl_exponent = 1;

    using RHSType = treesap::NoOpRHS<1, 1>;
    using InitType = treesap::FunctionInit<RHSType::ncomp>;
    using PDEModelType = treesap::PDEModel<RHSType, InitType>;

    RHSType rhs{};
    InitType init({"exp(-((x-0.2)^2 + y^2 + z^2) / 0.05^2) - exp(-((x+0.2)^2 + y^2 + z^2) / 0.05^2)"});
    PDEModelType pde_model({"f"}, geom, cfl_factor, cfl_exponent, rhs, init);

    // set up AMR model
    using ErrorEstimatorType = treesap::LohnerEstimator<RHSType::ncomp>;
    using AMRModelType = treesap::AMRModel<ErrorEstimatorType>;
    amrex::AmrInfo amr_info;

    amr_info.max_level = 3;

    amr_info.ref_ratio = {amrex::IntVect(2)};

    amr_info.blocking_factor = {amrex::IntVect(8)};

    amr_info.max_grid_size = {amrex::IntVect(64)};

    amr_info.n_error_buf = {amrex::IntVect(1)};

    amr_info.grid_eff = 0.7;
    amr_info.n_proper = 1;
    amr_info.verbose = 0;
    AMRModelType amr_model(amr_info, 2);

    // set up MultiLevelIntegrator
    treesap::MultiLevelIntegrator<treesap::scheme::RK4<PDEModelType>, PDEModelType, AMRModelType> integrator(pde_model,
                                                                                                             amr_model);

    integrator.initialise(0);
    integrator.step();
    std::cout << "testMultiLevelIntegratorInit() done." << std::endl;
}