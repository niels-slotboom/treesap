
// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides derivative wrappers for tensor alias implementations over structured grid stencils.
 */

#pragma once

#include "pde-model/tensor-alias/TensorAliasBase.hpp"
#include "stencil_impl.hpp"

namespace treesap {
namespace stencil {

/**
 * @brief Evaluates a centred derivative stencil on a tensor alias.
 * @tparam order Derivative order, corresponding to the number of directional derivatives taken. Only first-, second-
 * and third-order derivatives are supported.
 * @tparam directions Compile-time array specifying the directions along which the derivatives are taken, with
 * `x = 0`, `y = 1` and `z = 2`. Its size is determined by `order`.
 * @tparam ngrow Amount of neighbours in either direction; the stencil width is `2 * ngrow + 1`.
 * @tparam apply_grid_scaling Whether to apply the inverse grid-spacing factors to the stencil result.
 * @tparam AliasType Type of the tensor alias.
 *
 * @note The derivative stencils are unrolled at compile time and do not produce runtime call overhead.
 *
 * @param tensor Reference to the tensor alias to evaluate the stencil on.
 * @param tensor_indices Indices specifying the tensor component to be differentiated.
 * @param idx Index vector of the stencil centre cell.
 * @param geom GPU-safe domain geometry data used to determine grid-spacing factors.
 *
 * @return A finite-difference approximation to the derivative of the tensor component specified by
 * `tensor_indices`, with the order and directions specified by `order` and `directions`.
 *
 * The stencil width is `2 * ngrow + 1`, and requires the aliased array to provide `ngrow` ghost cells in each
 * direction. Grid-spacing factors are applied when `apply_grid_scaling` is `true`. For implementation details see
 * `treesap::stencil_impl`.
 */
template <int order, IndexArray<order> directions, int ngrow, bool apply_grid_scaling = true, typename AliasType>
    requires(tensor::TensorAliasImplementation<AliasType>)
AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE std::remove_cv_t<typename AliasType::Base::arr_t>
derivative(const AliasType& tensor, const IndexArray<AliasType::rank>& tensor_indices, const amrex::IntVect& idx,
           const amrex::GeometryData& geom) {
    static_assert(order >= 1 && order <= 3, "Only first, second and third derivatives are supported");

    return stencil_impl::derivative_impl<order, directions, ngrow, apply_grid_scaling,
                                         typename AliasType::Base::arr_t>::eval(idx[dir::x], idx[dir::y], idx[dir::z],
                                                                                AliasType::Base::get_absolute(
                                                                                    tensor_indices),
                                                                                tensor.arr, geom);
}

} // namespace stencil
} // namespace treesap
