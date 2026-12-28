// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Defines the concepts specifying the interfaces for AMR error estimators and AMR models.
 */

#pragma once

#include <AMReX_AmrMesh.H>
#include <AMReX_Interpolater.H>

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace treesap {

/**
 * @brief Concept specifying the interface required of an AMR error estimator.
 *
 * An error estimator must be trivially copyable and provide compile-time
 * constants @c ncomp and @c ngrow specifying the number of state components
 * it evaluates and the number of ghost cells required by its estimation
 * stencil, respectively.
 *
 * It must also provide a component-indexed call operator returning a value
 * convertible to @c bool, indicating whether the evaluated cell should be
 * tagged for refinement.
 *
 * @tparam F Error estimator type.
 */
template <typename F>
concept ErrorEstimatorConcept = std::is_trivially_copyable_v<F> && requires {
    typename std::integral_constant<int,
                                    F::ncomp>; // Number of state components to evaluate; should match the PDE model.
    typename std::integral_constant<int, F::ngrow>; // Number of ghost cells required by the estimation stencil.
    requires F::ncomp > 0;
    requires F::ngrow >= 0;
} && []<std::size_t... Is>(std::index_sequence<Is...>) {
    // Check that the component-indexed error estimator call operator is valid for every component.
    return (requires(const F & f,
                     const amrex::IntVect & idx,                   ///< Grid index of the cell being evaluated.
                     amrex::Real time,                             ///< Current simulation time.
                     const amrex::Array4<const amrex::Real> & arr, ///< View into the source FAB data buffer.
                     const amrex::GeometryData & geom              ///< GPU-compatible grid geometry data.
            ) {
        { f.template operator()<static_cast<int>(Is)>(idx, time, arr, geom) } -> std::convertible_to<bool>;
    } && ...);
}(std::make_index_sequence<F::ncomp>{});

/**
 * @brief Concept specifying the interface required of an AMR model.
 *
 * An AMR model must provide an error estimator satisfying
 * @c ErrorEstimatorConcept, along with the AMR configuration, interpolation
 * strategy, and runtime parameters required by the @c treesap::MultiLevelIntegrator
 *
 * The model's @c ncomp and @c ngrow constants must agree with those of its
 * error estimator.
 *
 * @tparam M AMR model type.
 */
template <typename M>
concept AMRModelConcept = requires {
    typename M::ErrorEstimatorType;
    typename std::integral_constant<int, M::ncomp>; // Number of state components; should match the PDE model.
    typename std::integral_constant<int, M::ngrow>; // Number of ghost cells required for error estimation.
    requires M::ncomp > 0;
    requires M::ngrow >= 0;
    requires M::ErrorEstimatorType::ncomp == M::ncomp;
    requires M::ErrorEstimatorType::ngrow == M::ngrow;
} && requires(const M& m) {
    requires ErrorEstimatorConcept<typename M::ErrorEstimatorType>;
    { m.get_average_down_at_init() } -> std::same_as<bool>;
    { m.get_regrid_interval() } -> std::same_as<int>;
    { m.get_error_estimator() } -> std::same_as<const typename M::ErrorEstimatorType&>;
    { m.get_amr_info() } -> std::same_as<const amrex::AmrInfo&>;
    { m.get_interpolator() } -> std::same_as<amrex::Interpolater&>;
};

} // namespace treesap