// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the @c treesap::LohnerEstimator for curvature-based AMR error estimation.
 */

#pragma once

#include <AMReX.H>

#include "amr/AMRModelConcepts.hpp"
#include "stencil/stencil.hpp"
#include "tensor/RankNAlias.hpp"
#include "tensor/SymRank2Alias.hpp"
#include "tensor/tensor_operations.hpp"

namespace treesap {

/**
 * @brief Löhner-type error estimator based on the first and second spatial derivatives
 *        of a state variable.
 *
 * The estimator compares the magnitude of the Hessian against the magnitude of the
 * gradient, using a regularisation scale to avoid division by zero in regions where
 * the gradient vanishes.
 *
 * For a state component \f$u\f$, the error indicator is defined as
 *
 * \f[
 *     \eta_{\mathrm{L}} =
 *     \frac{\displaystyle\sum_{i,j}
 *         \left(\partial_i\partial_j u\right)^2}
 *     {\displaystyle\sum_i \left(\partial_i u\right)^2 + s^2}
 *     =
 *     \frac{\lVert\nabla^2 u\rVert_{\mathrm{F}}^2}
 *     {\lVert\nabla u\rVert_2^2 + s^2},
 * \f]
 *
 * where \f$s\f$ is the regularisation scale and \f$\lVert\cdot\rVert_{\mathrm{F}}\f$ is the Frobenius norm.
 * A cell is tagged if
 * \f[
 *     \eta_{\mathrm{L}} > \tau^2,
 * \f]
 *
 * with \f$\tau\f$ denoting the tagging threshold.
 *
 * The spatial derivatives are evaluated using the \f$\texttt{ngrow} = 1\f$ finite-difference stencils
 * provided by @c treesap::stencil.
 *
 * @tparam ncomp_ Number of components. Must match the number
 *                of components in the associated PDE model.
 */
template <int ncomp_> struct LohnerEstimator {
    static constexpr int ncomp = ncomp_; ///< Number of components.
    static constexpr int ngrow =
        1; ///< Number of ghost cells required; implementation uses \f$\texttt{ngrow} = 1\f$ stencils.

    amrex::Real scale = 1;         ///< Regularisation scale \f$s\f$ in the error indicator.
    amrex::Real threshold = 0.025; ///< Tagging threshold \f$\tau\f$.

    /**
     * @brief Evaluates the Löhner-type error indicator at a given cell.
     *
     * Computes the spatial gradient and Hessian of the selected state component
     * and returns whether the resulting error indicator exceeds the prescribed
     * threshold.
     *
     * @tparam comp Index of the state component being evaluated.
     * @param idx Grid index of the cell at which the error indicator is evaluated.
     * @param time Current simulation time. Accepted to satisfy the error estimator
     *             interface; the present estimator is time-independent.
     * @param arr View into the source FAB data buffer.
     * @param geom Grid geometry data used to evaluate the spatial derivatives.
     *
     * @return @c true if the cell should be tagged for refinement, otherwise @c false.
     */
    template <int comp>
    AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE bool operator()(const amrex::IntVect& idx, amrex::Real time,
                                                             const amrex::Array4<const amrex::Real> arr,
                                                             const amrex::GeometryData& geom) const {
        using namespace tensor;
        using namespace stencil;

        SymRank2Alias<>::Temporary hessian;
        VectorAlias<>::Temporary grad;
        static_for<3>([&]<int a> {
            static_for<a + 1>(
                [&]<int b> { hessian({a, b}) = derivative<2, {a, b}, ngrow, false>(arr, comp, idx, geom); });
            grad({a}) = derivative<1, {a}, ngrow, false>(arr, comp, idx, geom);
        });

        amrex::Real hessian_squared = contract<2>([&]<int a, int b> { return hessian({a, b}) * hessian({a, b}); });
        amrex::Real grad_squared = contract([&]<int a> { return grad({a}) * grad({a}); });

        amrex::Real error_est = hessian_squared / (grad_squared + scale * scale);
        return (error_est > threshold * threshold);
    }
};

static_assert(ErrorEstimatorConcept<LohnerEstimator<1>>);

} // namespace treesap