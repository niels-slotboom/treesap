// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides finite-difference derivative stencils and Kreiss-Oliger dissipation operators for AMReX arrays.
 */

#pragma once
#include <AMReX.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>

#include "stencil_impl.hpp"

namespace treesap {

/**
 * @namespace treesap::stencil
 * @brief Defines compile-time resolved derivative stencils and related operators (up to third
 * derivatives, arbitrary stencil width).
 */
namespace stencil {
/**
 * @brief Evaluates a centred derivative stencil on a raw `amrex::Array4` component.
 * @tparam order Derivative order, corresponding to the number of directional derivatives taken. Only first-, second-
 * and third-order derivatives are supported.
 * @tparam directions Compile-time array specifying the directions along which the derivatives are taken, with
 * `x = 0`, `y = 1` and `z = 2`. Its size is determined by `order`.
 * @tparam ngrow Amount of neighbours in either direction; the stencil width is `2 * ngrow + 1`.
 * @tparam apply_grid_scaling Whether to apply the inverse grid-spacing factors to the stencil result.
 * @tparam ArrayType Type of the data stored in the `arr` argument, which may be const-qualified.
 *
 * @note The derivative stencils are unrolled at compile time and do not produce runtime call overhead.
 *
 * @param arr Reference to the array to evaluate the stencil on.
 * @param comp Component index in the MultiFab component range.
 * @param idx Index vector of the stencil centre cell.
 * @param geom GPU-safe domain geometry data used to determine grid-spacing factors.
 *
 * @return A finite-difference approximation to the derivative of
 * `arr(idx, comp)`, with the order and directions specified by `order` and `directions`.
 *
 * The stencil width is `2 * ngrow + 1`, and requires `arr` to provide `ngrow` ghost cells in each direction.
 * Grid-spacing factors are applied when `apply_grid_scaling` is `true`. For implementation details see
 * `treesap::stencil_impl`.
 */
template <int order, IndexArray<order> directions, int ngrow, bool apply_grid_scaling = true,
          typename ArrayType = const amrex::Real>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::remove_cv_t<ArrayType>
derivative(const amrex::Array4<ArrayType>& arr, int comp, const amrex::IntVect& idx, const amrex::GeometryData& geom) {
    static_assert(order >= 1 && order <= 3, "Only first, second and third derivatives are supported");

    return stencil_impl::derivative_impl<order, directions, ngrow, apply_grid_scaling, ArrayType>::eval(
        idx[dir::x], idx[dir::y], idx[dir::z], comp, arr, geom);
}

// --- --- --- KREISS-OLIGER DISSIPATION TERMS --- --- ---
/**
 * @brief Computes the Kreiss-Oliger (KO) dissipation term along a given coordinate direction `dir`.
 * @tparam order Order of the KO operator.
 * @tparam dir Coordinate direction along which KO operator is evaluated.
 * @tparam ArrayType Type of the data stored in the `arr` argument.
 * @note The KO stencils are unrolled at compile time and do not produce runtime call overhead.
 * @param arr Reference to the array to evaluate stencil on.
 * @param comp Component index in the MultiFab component range.
 * @param idx Index vector of the stencil center cell.
 * @param geom GPU-safe domain geometry data used to determine the grid-spacing factor.
 * @return Value of the KO operator evaluation \f$\mathcal{D}_\text{KO}\verb|arr|(\verb|idx, comp|)\f$.
 *
 * The stencil width is `2 * order + 1`, and requires `arr` to provide `ngrow = order` ghost cells. In this context, the
 * Kreiss-Oliger dissipation term of order \f$r = \verb|order|\f$ is normalised as
 * \f[
 *      \mathcal{D}_\text{KO}^r = (-1)^{r+1}\frac{\Delta x^{2r-1}}{2^{2r}}(D_+ D_-)^r,
 * \f]
 * where \f$D_+\f$ and \f$D_-\f$ are the forward and backward difference operators, respectively, given by
 * \f[
 *      D_\pm f(x) = \pm \frac{f(x\pm \Delta x)-f(x)}{\Delta x}.
 * \f]
 */
template <int order, int dir, typename ArrayType>
AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE std::remove_cv_t<ArrayType> kreiss_oliger(const amrex::Array4<ArrayType>& arr,
                                                                                   int comp, const amrex::IntVect& idx,
                                                                                   const amrex::GeometryData& geom) {
    using namespace cexprmath;

    const int i = idx[dir::x];
    const int j = idx[dir::y];
    const int k = idx[dir::z];

    static_assert(order > 0, "Kreiss-Oliger stencil order must be greater than zero");
    constexpr int i_offset = (dir == dir::x) ? 1 : 0;
    constexpr int j_offset = (dir == dir::y) ? 1 : 0;
    constexpr int k_offset = (dir == dir::z) ? 1 : 0;

    constexpr int r = order;
    constexpr double norm = 1.0 / static_cast<double>(power(2, 2 * order));
    amrex::Real grid_fac = 1.0 / geom.CellSize(dir);

    std::remove_cv_t<ArrayType> result = -binom(2 * r, r) * arr(i, j, k, comp);
#pragma unroll
    for (int s = 1; s <= order; ++s) {
        result += -alternating_sign(s) * binom(2 * r, r + s) *
                  (arr(i + s * i_offset, j + s * j_offset, k + s * k_offset, comp) +
                   arr(i - s * i_offset, j - s * j_offset, k - s * k_offset, comp));
    }
    return result * norm * grid_fac;
}

} // namespace stencil

} // namespace treesap