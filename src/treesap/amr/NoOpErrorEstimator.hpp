// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the @c treesap::NoOpErrorEstimator, a constant-valued error
 *        estimator intended primarily for AMR testing purposes.
 */
#pragma once

#include "AMRModelConcepts.hpp"
#include <AMReX.H>

namespace treesap {

/**
 * @brief Minimal implementation of @c ErrorEstimatorConcept that assigns the
 *        same tagging value to every cell, independently of its state.
 *
 * This estimator is useful for testing AMR infrastructure without requiring
 * an actual error estimation criterion. Depending on @p tag_val, it either
 * tags no cells or tags every cell.
 *
 * @tparam ncomp_ Number of state components in the MultiFab being evaluated.
 * @tparam tag_val Constant tagging value. Defaults to @c false, which tags
 *                 no cells; @c true tags every cell.
 */
template <int ncomp_, bool tag_val = false> struct NoOpErrorEstimator {
    static constexpr int ncomp = ncomp_; ///< Number of state components, forwarded to @c ErrorEstimatorConcept.
    static constexpr int ngrow = 0;      ///< Number of ghost cells required. No stencil operations are performed.

    /**
     * @brief Returns the constant tagging value.
     *
     * The result is independent of the cell index, evaluation time, state
     * variables, and grid geometry. The component index is accepted to satisfy
     * the error estimator interface but does not affect the result.
     *
     * @tparam comp Component index being evaluated.
     * @param idx Cell index at which the tagging criterion is evaluated.
     * @param time Physical time at which the tagging criterion is evaluated.
     * @param arr State data associated with the cell.
     * @param geom Geometrical information for the grid being evaluated.
     *
     * @return @c tag_val, indicating whether the cell should be tagged.
     */
    template <int comp>
    AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE bool operator()(const amrex::IntVect& idx, amrex::Real time,
                                                             const amrex::Array4<const amrex::Real> arr,
                                                             const amrex::GeometryData& geom) const {
        return tag_val;
    }
};

static_assert(ErrorEstimatorConcept<NoOpErrorEstimator<1, true>>);

} // namespace treesap