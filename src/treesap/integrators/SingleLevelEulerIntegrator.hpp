// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the concrete `treesap::SingleLevelEulerIntegrator` implementation of `treesap::Integrator`.
 */

#pragma once
#include "AMReX_Array4.H"
#include "AMReX_MFIter.H"
#include "SingleLevelIntegrator.hpp"
#include "util/static_for.hpp"

namespace treesap {

/**
 * @brief Concrete `SingleLevelIntegrator` implementation for the forward Euler scheme.
 * @tparam PDEModelType Type of the PDE model to be forwarded to the base class template `Integrator`.
 *
 * For a PDE of the form
 * \f[
 *      \partial_t \Phi = F(\Phi,t),
 * \f]
 * with \f$F = \verb|model.get_rhs()|\f$, the forward Euler scheme prescribes the update equation
 * \f[
 *      \verb|state_next| = \verb|state_current| + \verb|dt_hint| \cdot F(\verb|state_current|,t).
 * \f]
 */
template <typename PDEModelType>
    requires PDEModelConcept<PDEModelType>
class SingleLevelEulerIntegrator final : public SingleLevelIntegrator<PDEModelType> {
    using Base = SingleLevelIntegrator<PDEModelType>;

    // bring member constants into class scope
    using Base::ncomp;
    using Base::ngrow;

    // bring protected members into scope
    using Base::model;
    using Base::state_current;
    using Base::state_next;
    using Base::time;

    using typename Base::RHSType;

  public:
    /**
     * @brief Initialize the Runge-Kutta 4 integrator.
     * @param model_ PDE model instance.
     * @param max_box_size Maximum box dimensions used to partition the computational domain.
     */
    SingleLevelEulerIntegrator(PDEModelType model_, const amrex::IntVect& max_box_size)
        : Base(std::move(model_), max_box_size) {}

  protected:
    /**
     * @brief Compute the new state with the Euler method.
     * @param delta_time Size of the time step.
     *
     * The update equation is
     * \f[
     *      \verb|state_next| = \verb|state_current| + \verb|dt_hint| \cdot F(\verb|state_current|,t),
     * \f]
     * where \f$F = \verb|model.get_rhs()|\f$.
     */
    amrex::Real computeNextState(amrex::Real dt) override {
        // make local for lambda capture
        RHSType rhs = model.get_rhs();
        amrex::Real time_ = time;
        amrex::GeometryData geom = model.get_geometry().data();
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            for (amrex::MFIter mfi(state_current, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& box = mfi.tilebox();
                amrex::Array4<const amrex::Real> arr_old = state_current.const_array(mfi);
                amrex::Array4<amrex::Real> arr_new = state_next.array(mfi);

                amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    const amrex::IntVect idx{i, j, k};
                    typename RHSType::Workspace workspace{};
                    static_for<ncomp>([=, &workspace] AMREX_GPU_DEVICE<int comp>() {
                        arr_new(idx, comp) = arr_old(idx, comp) +
                                             dt * rhs.template operator()<comp>(idx, time_, arr_old, geom, workspace);
                    });
                });
            }
        }
        return dt;
    }
};

}; // namespace treesap