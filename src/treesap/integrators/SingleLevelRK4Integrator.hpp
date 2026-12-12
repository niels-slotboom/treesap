// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the concrete `treesap::SingleLevelRK4Integrator` implementation of `treesap::Integrator`.
 */

#pragma once
#include "AMReX_MFIter.H"
#include "SingleLevelIntegrator.hpp"
#include "util/static_for.hpp"

namespace treesap {

/**
 * @brief Concrete `SingleLevelIntegrator` implementation for the classical fourth-order Runge-Kutta (RK4) scheme.
 * @tparam PDEModelType Type of the PDE model to be forwarded to the base class template `Integrator`.
 *
 * For a PDE of the form
 * \f[
 *     \partial_t \Phi = F(\Phi,t),
 * \f]
 * with \f$F = \verb|model.get_rhs()|\f$, the classical fourth-order Runge-Kutta scheme evaluates four stages per step:
 * \f[
 *     \begin{aligned}
 *         k_1 &= F(\Phi^n, t^n), \\
 *         k_2 &= F\left(\Phi^n + \frac{\Delta t}{2} k_1, t^n + \frac{\Delta t}{2}\right), \\
 *         k_3 &= F\left(\Phi^n + \frac{\Delta t}{2} k_2, t^n + \frac{\Delta t}{2}\right), \\
 *         k_4 &= F(\Phi^n + \Delta t \, k_3, t^n + \Delta t),
 *     \end{aligned}
 * \f]
 * and combines them via the update equation
 * \f[
 *     \Phi^{n+1} = \Phi^n + \frac{\Delta t}{6} \left( k_1 + 2k_2 + 2k_3 + k_4 \right).
 * \f]
 */
template <typename PDEModelType>
    requires PDEModelConcept<PDEModelType>
class SingleLevelRK4Integrator final : public SingleLevelIntegrator<PDEModelType> {
    using Base = SingleLevelIntegrator<PDEModelType>;

  private: // import base class members to scope
    using Base::ncomp;
    using Base::ngrow;

    using Base::ba;
    using Base::dm;
    using Base::FillPatch;

    using Base::model;

    using Base::state_current;
    using Base::state_next;
    using Base::steps;
    using Base::time;

    using typename Base::RHSType;

  public:
    /**
     * @brief Initialize the Runge-Kutta 4 integrator.
     * @param model_ PDE model instance.
     * @param max_box_size Maximum box dimensions used to partition the computational domain.
     */
    SingleLevelRK4Integrator(PDEModelType model_, const amrex::IntVect& max_box_size)
        : Base(std::move(model_), max_box_size), init(state_current), acc(state_next), arg(ba, dm, ncomp, ngrow),
          arg_next(ba, dm, ncomp, ngrow) {}

  private:                                // coefficients
    static constexpr int stage_count = 4; ///< Number of integration stages.
    static constexpr amrex::Array<amrex::Real, stage_count> a_fraction_arr{0.0, 0.5, 0.5,
                                                                           1.0}; ///< Stage time offset coefficients.
    static constexpr amrex::Array<amrex::Real, stage_count> b_fraction_arr{
        1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0}; ///< Stage accumulation coefficients.

  public: // public interface
    /**
     * @brief Compute the new state using four Runge-Kutta stages.
     * @param delta_time Size of the time step.
     *
     * The update equation is
     * \f[
     *     \Phi^{n+1} = \Phi^n + \frac{\Delta t}{6} \left( k_1 + 2k_2 + 2k_3 + k_4 \right).
     * \f]
     * with \f$\Phi^n = \verb|state_current|\f$, \f$\Phi^{n+1} = \verb|state_next|\f$, and
     * \f[
     *     \begin{aligned}
     *         k_1 &= F(\Phi^n, t^n), \\
     *         k_2 &= F\left(\Phi^n + \frac{\Delta t}{2} k_1, t^n + \frac{\Delta t}{2}\right), \\
     *         k_3 &= F\left(\Phi^n + \frac{\Delta t}{2} k_2, t^n + \frac{\Delta t}{2}\right), \\
     *         k_4 &= F(\Phi^n + \Delta t \, k_3, t^n + \Delta t).
     *     \end{aligned}
     * \f]
     */
    amrex::Real computeNextState(amrex::Real dt) override {
        runStage<0>(dt);
        runStage<1>(dt);
        runStage<2>(dt);
        runStage<3>(dt);
        return dt;
    }

  private: // fused stage kernel
    /**
     * @brief Execute a single integration stage.
     * @tparam stage_number Index of the current stage.
     * @param dt Size of the time step.
     *
     * Computes the stage increment \f$k_i\f$ for stage \f$i\f$ using the update formula
     * \f[
     *     \Phi^{(i)} = \Phi^n + \Delta t \sum_{j=1}^{i-1} a_{ij} k_j,
     * \f]
     * evaluates \f$k_i = F(\Phi^{(i)}, t^n + c_i \Delta t)\f$, and accumulates it into the final state register.
     */
    template <int stage_number> void runStage(amrex::Real dt) {
        constexpr bool is_first = (stage_number == 0);
        constexpr bool is_last = (stage_number == (stage_count - 1));

        amrex::Real a_next = dt * a_fraction_arr[(stage_number + 1) % stage_count];
        amrex::Real time_arg = time + dt * a_fraction_arr[stage_number];
        amrex::Real b = dt * b_fraction_arr[stage_number];

        if constexpr (!is_first) { // finalise arg for rhs evaluation
            std::swap(arg_next, arg);
            FillPatch(arg, time_arg);
        }

        RHSType rhs_ = model.get_rhs(); // local copy for lambda capture
        amrex::GeometryData geom = model.get_geometry().data();

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            for (amrex::MFIter mfi(init, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                amrex::Box box = mfi.tilebox();
                amrex::Array4<const amrex::Real> init_arr = init.const_array(mfi);
                amrex::Array4<amrex::Real> acc_arr = acc.array(mfi);
                amrex::Array4<const amrex::Real> arg_arr = arg.const_array(mfi);
                amrex::Array4<amrex::Real> arg_next_arr = arg_next.array(mfi);
                amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    const amrex::IntVect idx{i, j, k};
                    typename RHSType::Workspace workspace{};
                    static_for<ncomp>([=, &workspace] AMREX_GPU_DEVICE<int comp>() {
                        // compute stage k_i for current voxel and accumulate
                        amrex::Real stage;
                        if constexpr (is_first) {
                            stage = rhs_.template operator()<comp>(idx, time_arg, init_arr, geom, workspace);
                            acc_arr(idx, comp) = init_arr(idx, comp) + b * stage;
                        } else {
                            stage = rhs_.template operator()<comp>(idx, time_arg, arg_arr, geom, workspace);
                            acc_arr(idx, comp) += b * stage;
                        }

                        // prepare arg_next if there is a next stage
                        if constexpr (!is_last) {
                            arg_next_arr(idx, comp) = init_arr(idx, comp) + a_next * stage;
                        }
                    });
                });
            }
        }
    }

  private: // class members
    // aliases for existing base class registers
    const amrex::MultiFab& init; ///< Reference to the initial state container.
    amrex::MultiFab& acc;        ///< Reference to the accumulated state container.
    // temporary registers for more efficient evaluation
    amrex::MultiFab arg;      ///< Temporary container for current stage argument.
    amrex::MultiFab arg_next; ///< Temporary container for next stage argument.
};

} // namespace treesap