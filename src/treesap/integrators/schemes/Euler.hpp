// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the explicit forward Euler time integration scheme.
 */

#pragma once

#include "AMReX_Geometry.H"
#include "SchemeBase.hpp"
#include "pde-model/PDEModelConcepts.hpp"

namespace treesap {

namespace scheme {

/**
 * @brief Explicit forward Euler integration scheme for a single AMR level.
 *
 * Advances the solution by one time step using the forward Euler method:
 *
 * \f[
 *     u^{n+1}_{i,c} = u^n_{i,c}
 *         + \Delta t\,\mathcal{R}_c(u^n,t_n)_i,
 * \f]
 *
 * where \f$u^n_{i,c}\f$ denotes component \f$c\f$ of the solution at grid index
 * \f$i\f$, and \f$\mathcal{R}\f$ is the right-hand side provided by the PDE model.
 *
 * The right-hand side is evaluated independently at each cell using the
 * current state and the geometry of the level being advanced. The scheme
 * requires no scratch MultiFabs.
 *
 * @tparam PDEModelType PDE model providing the right-hand side. Must satisfy
 *                      @c PDEModelConcept.
 */
template <typename PDEModelType>
    requires(PDEModelConcept<PDEModelType>)
class Euler : public SchemeBase<0, PDEModelType> {
    using Base = SchemeBase<0, PDEModelType>;
    using Base::Base;
    using Base::FillPatch;
    using Base::pde_model;

    using RHSType = typename PDEModelType::RHSType;
    static constexpr int ncomp = PDEModelType::ncomp;

  public:
    /**
     * @brief Advances the solution by one forward Euler time step.
     *
     * Evaluates the PDE right-hand side at every valid cell and updates all
     * state components according to the forward Euler formula. A separate
     * RHS workspace is instantiated for each cell.
     *
     * The current state is assumed to have valid ghost cells at @p time, as
     * required by the base scheme interface. Only the valid cells of @p next
     * are updated; filling its ghost cells is left to the caller.
     *
     * @param current State at the beginning of the time step. Its valid and
     *                ghost cells must contain data at @p time.
     * @param[out] next Receives the updated state at @p time + @p dt in its
     *                  valid cells.
     * @param scratch Unused scratch storage. The scheme requires no scratch
     *                MultiFabs.
     * @param time Physical time at which the right-hand side is evaluated.
     * @param dt Time step size.
     * @param geom Geometry of the level being advanced, used to construct
     *             geometry data for the RHS evaluation.
     */
    void computeNextState(const amrex::MultiFab& current, amrex::MultiFab& next,
                          amrex::Array<amrex::MultiFab, 0> scratch, amrex::Real time, amrex::Real dt,
                          const amrex::Geometry& geom) final override {

        RHSType rhs = pde_model.get_rhs();

        amrex::GeometryData geom_data = geom.data();
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            for (amrex::MFIter mfi(current, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& box = mfi.tilebox();
                amrex::Array4<const amrex::Real> arr_current = current.const_array(mfi);
                amrex::Array4<amrex::Real> arr_next = next.array(mfi);

                amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    const amrex::IntVect idx{i, j, k};
                    typename RHSType::Workspace workspace{};
                    static_for<ncomp>([=, &workspace] AMREX_GPU_DEVICE<int comp>() {
                        arr_next(idx, comp) =
                            arr_current(idx, comp) +
                            dt * rhs.template operator()<comp>(idx, time, arr_current, geom_data, workspace);
                    });
                });
            }
        }
    }
};

} // namespace scheme
} // namespace treesap