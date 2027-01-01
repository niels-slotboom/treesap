#pragma once

#include "integrators/schemes/SchemeBase.hpp"
#include "pde-model/PDEModelConcepts.hpp"
#include "util/static_for.hpp"
#include <numeric>

namespace treesap {
namespace scheme {

/**
 * @brief Explicit Runge–Kutta scheme with a lower-bidiagonal Butcher matrix.
 *
 * Each stage depends only on the derivative computed by the immediately
 * preceding stage. In particular, the method is defined by
 *
 * \f[
 * K_1 = F(t_n, U_n),
 * \f]
 *
 * \f[
 * K_i = F(t_n + \alpha_i \Delta t,\,
 *          U_n + \alpha_i \Delta t\, K_{i-1}),
 * \qquad i \geq 2,
 * \f]
 *
 * \f[
 * U_{n+1} = U_n + \Delta t \sum_{i=1}^{s} \beta_i K_i.
 * \f]
 *
 * The first coefficient \f$\alpha_1\f$ is zero. For subsequent stages,
 * \f$\alpha_i\f$ is both the subdiagonal Butcher coefficient
 * \f$a_{i,i-1}\f$ and the corresponding time abscissa \f$c_i\f$.
 *
 * Two scratch MultiFabs are used to alternate between intermediate stage
 * states. The current state is never modified, while the next state is
 * initialised during the first stage and accumulates the weighted stage
 * derivatives thereafter.
 *
 * @tparam PDEModelType PDE model type.
 * @tparam stage_count Number of Runge–Kutta stages.
 * @tparam alpha Stage coefficients defining the subdiagonal of the Butcher
 *         matrix and the time abscissae. The first entry must be zero.
 * @tparam beta Weights used to combine the stage derivatives into the
 *         final solution. Their sum must be one for consistency.
 */
template <typename PDEModelType, int stage_count, std::array<amrex::Real, stage_count> alpha,
          std::array<amrex::Real, stage_count> beta>
    requires(PDEModelConcept<PDEModelType>)
class ChainRK : public SchemeBase<2, PDEModelType> {
    static_assert(stage_count > 0); // At least one stage is required.
    static_assert(alpha[0] == 0.0); // The first stage is evaluated at the current state and time.

    static_assert([] { // Consistency requires the weights to sum to one.
        constexpr amrex::Real beta_sum = std::accumulate(beta.begin(), beta.end(), amrex::Real{0});
        return beta_sum >= 1.0 - 1e-12 && beta_sum <= 1.0 + 1e-12;
    }());

    static_assert([] { // Restrict all stage abscissae to the interval [0, 1].
        for (int i = 0; i < stage_count; ++i) {
            if (alpha[i] < 0.0 || alpha[i] > 1.0)
                return false;
        }
        return true;
    }());

    using Base = SchemeBase<2, PDEModelType>;
    using Base::Base;
    using Base::FillPatch;
    using Base::pde_model;

    using RHSType = typename PDEModelType::RHSType;
    static constexpr int ncomp = PDEModelType::ncomp;

  public:
    /**
     * @brief Advances one level using the chain Runge–Kutta method.
     *
     * The two scratch MultiFabs are alternated between successive
     * intermediate stage states. No scratch contents are assumed to be
     * initialised on entry.
     *
     * @pre The valid and ghost cells of @p current contain data at @p time.
     *
     * @post The valid cells of @p next contain the solution at @p time + @p dt.
     *       Its ghost cells are not filled.
     *
     * @param current State at the beginning of the time step.
     * @param[out] next Receives the advanced state.
     * @param scratch Two MultiFabs used to store intermediate stage states.
     *        Ghost cells are filled before a stage state is used as input
     *        to the RHS.
     * @param time Time of the current state.
     * @param dt Time-step size.
     * @param geom Geometry of the level being advanced.
     */
    void computeNextState(const amrex::MultiFab& current, amrex::MultiFab& next,
                          amrex::Array<amrex::MultiFab, 2> scratch, amrex::Real time, amrex::Real dt,
                          const amrex::Geometry& geom) final override {

        // Stages are executed in order, since each stage depends on the
        // derivative computed by its immediate predecessor.
        static_for<stage_count>(
            [&]<int stage_number>() { executeStage<stage_number>(current, next, scratch, time, dt, geom); });
    }

  private:
    /**
     * @brief Computes one Runge–Kutta stage and prepares the next one.
     *
     * For stage \f$i\f$, the input state is
     *
     * \f[
     * Y_i =
     * \begin{cases}
     * U_n, & i = 1,\\
     * U_n + \Delta t\,\alpha_{i-1}K_{i-1}, & i > 1.
     * \end{cases}
     * \f]
     *
     * The RHS is evaluated at time \f$t_n + \Delta t\,\alpha_{i-1}\f$.
     * Its contribution to the final solution is accumulated in @p next
     * using \f$\beta_{i-1}\f$.
     *
     * Unless this is the final stage, the next intermediate state is formed as
     *
     * \f[
     * Y_{i+1} = U_n + \Delta t\,\alpha_i K_i.
     * \f]
     *
     * @tparam stage_number Zero-based stage index.
     *
     * @param current Unmodified state at the beginning of the time step.
     * @param next Accumulator for the final solution.
     * @param scratch Alternating storage for intermediate stage states.
     * @param time Beginning of the time step.
     * @param dt Time-step size.
     * @param geom Geometry of the level being advanced.
     */
    template <int stage_number>
    void executeStage(const amrex::MultiFab& current, amrex::MultiFab& next, amrex::Array<amrex::MultiFab, 2>& scratch,
                      amrex::Real time, amrex::Real dt, const amrex::Geometry& geom) {

        // Alternate the input and output scratch MultiFabs at each stage.
        constexpr int arg_index = stage_number % 2;

        amrex::MultiFab& arg = scratch[arg_index];
        amrex::MultiFab& arg_next = scratch[1 - arg_index];

        constexpr bool is_first = (stage_number == 0);
        constexpr bool is_last = (stage_number == stage_count - 1);

        // Coefficients for the current stage.
        amrex::Real time_arg = time + dt * alpha[stage_number];
        amrex::Real b = dt * beta[stage_number];

        if constexpr (!is_first) {
            // The previous stage wrote the valid cells of arg. Fill its ghost
            // cells at the time corresponding to this stage before evaluating
            // the RHS.
            FillPatch(arg, time_arg);
        }

        // Obtain a local RHS object for capture by the GPU kernel.
        RHSType rhs_ = pde_model.get_rhs();
        amrex::GeometryData geom_data = geom.data();

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            for (amrex::MFIter mfi(current, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                amrex::Box box = mfi.tilebox();

                amrex::Array4<const amrex::Real> current_arr = current.const_array(mfi);
                amrex::Array4<amrex::Real> next_arr = next.array(mfi);
                amrex::Array4<const amrex::Real> arg_arr = arg.const_array(mfi);
                amrex::Array4<amrex::Real> arg_next_arr = arg_next.array(mfi);

                amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    const amrex::IntVect idx{i, j, k};
                    typename RHSType::Workspace workspace{};

                    static_for<ncomp>([=, &workspace] AMREX_GPU_DEVICE<int comp>() {
                        // Evaluate the RHS for the current stage.
                        amrex::Real stage;

                        if constexpr (is_first) {
                            // The first stage uses the original state directly.
                            stage = rhs_.template operator()<comp>(idx, time_arg, current_arr, geom_data, workspace);

                            // Initialise the final-state accumulator.
                            next_arr(idx, comp) = current_arr(idx, comp) + b * stage;
                        } else {
                            // Subsequent stages use the intermediate state
                            // produced by the preceding stage.
                            stage = rhs_.template operator()<comp>(idx, time_arg, arg_arr, geom_data, workspace);

                            // Add this stage's weighted contribution.
                            next_arr(idx, comp) += b * stage;
                        }

                        if constexpr (!is_last) {
                            // Prepare the input state for the next stage:
                            // U_n + dt alpha[i+1] K_i.
                            constexpr amrex::Real alpha_next = alpha[stage_number + 1];
                            arg_next_arr(idx, comp) = current_arr(idx, comp) + dt * alpha_next * stage;
                        }
                    });
                });
            }
        }
    }
};
} // namespace scheme
} // namespace treesap