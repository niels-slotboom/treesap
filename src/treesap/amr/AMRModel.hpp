// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

#pragma once

/**
 * @file
 * @brief Provides the basic @c treesap::AMRModel class for specifying AMR parameters.
 */

#include "AMReX_AmrMesh.H"
#include "AMReX_Interpolater.H"

#include "AMRModelConcepts.hpp"
#include "error-estimators/NoOpErrorEstimator.hpp"

#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace treesap {

/**
 * @brief Container for the parameters and functors governing adaptive mesh refinement.
 *
 * @tparam ErrorEstimatorType_ Type of the error estimator used to determine which cells
 *                             are tagged for refinement. Must satisfy @c ErrorEstimatorConcept.
 * @tparam InterpolatorType Type of the spatial interpolator used for filling fine-level
 *                          ghost cells and interpolating coarse-level data. Must be derived
 *                          from @c amrex::Interpolater. Defaults to @c amrex::PCInterp.
 */
template <typename ErrorEstimatorType_, typename InterpolatorType = amrex::PCInterp>
    requires(ErrorEstimatorConcept<ErrorEstimatorType_> && std::derived_from<InterpolatorType, amrex::Interpolater>)
class AMRModel {
  public:
    using ErrorEstimatorType = ErrorEstimatorType_; ///< Type of the error estimator.

    static constexpr int ncomp =
        ErrorEstimatorType::ncomp; ///< Number of state components required by the error estimator.
    static constexpr int ngrow =
        ErrorEstimatorType::ngrow; ///< Number of ghost cells required by the error estimator's stencil.

    /**
     * @brief Constructs an @c AMRModel instance.
     *
     * @param amr_info AMReX AMR configuration used to initialise the @c amrex::AmrCore base,
     *                 including the refinement ratios and maximum refinement level.
     * @param regrid_interval Number of synchronisation points between successive regridding
     *                        operations. Must be at least one.
     * @param error_estimator Instance of the error estimator used to tag cells for refinement.
     *                        Defaults to value-initialisation of the specified
     *                        @c ErrorEstimatorType.
     * @param interpolator Spatial interpolator used for coarse-to-fine interpolation and
     *                     ghost-cell filling. Defaults to value-initialisation of the
     *                     specified @c InterpolatorType.
     * @param average_down_at_init Whether to average fine-level data down onto coarser levels
     *                             after initialisation of the AMR hierarchy. Defaults to
     *                             @c true.
     *
     * @throws std::invalid_argument If @p regrid_interval is less than one.
     */
    explicit AMRModel(amrex::AmrInfo amr_info, int regrid_interval,
                      ErrorEstimatorType error_estimator = ErrorEstimatorType{},
                      InterpolatorType interpolator = InterpolatorType{}, bool average_down_at_init = true)
        : average_down_at_init(average_down_at_init), regrid_interval(regrid_interval), amr_info(std::move(amr_info)),
          error_estimator(std::move(error_estimator)), interpolator(std::move(interpolator)) {
        if (regrid_interval < 1) {
            throw std::invalid_argument("AMRModel::AMRModel(): regrid_interval must be >= 1");
        }
    }

    /**
     * @brief Returns whether fine-level data is averaged down after initialisation.
     *
     * @return @c true if average-down is performed during initialisation, otherwise @c false.
     */
    bool get_average_down_at_init() const { return average_down_at_init; }

    /**
     * @brief Returns the interval between successive regridding operations.
     *
     * @return Number of synchronisation points between regridding operations.
     */
    int get_regrid_interval() const { return regrid_interval; }

    /**
     * @brief Returns the error estimator instance.
     *
     * @return Constant reference to the error estimator.
     */
    const ErrorEstimatorType& get_error_estimator() const { return error_estimator; }

    /**
     * @brief Returns the AMReX AMR configuration.
     *
     * @return Constant reference to the stored @c amrex::AmrInfo instance.
     */
    const amrex::AmrInfo& get_amr_info() const { return amr_info; }

    /**
     * @brief Returns the spatial interpolator instance.
     *
     * @return Mutable reference to the spatial interpolator.
     *
     * @note The interpolator is mutable to accommodate AMReX interfaces that require
     *       a non-const interpolator pointer when performing interpolation.
     */
    amrex::Interpolater& get_interpolator() const { return interpolator; }

  private:
    bool average_down_at_init = true;   ///< Whether to average fine-level data down after initialisation.
    int regrid_interval;                ///< Number of synchronisation points between successive regridding operations.
    amrex::AmrInfo amr_info;            ///< AMReX configuration used to initialise the AMR hierarchy.
    ErrorEstimatorType error_estimator; ///< Error estimator used to tag cells for refinement.
    mutable InterpolatorType
        interpolator; ///< Spatial interpolator; mutable to accommodate AMReX's non-const interpolation interface.
};

static_assert(AMRModelConcept<AMRModel<NoOpErrorEstimator<1, true>>>);

} // namespace treesap