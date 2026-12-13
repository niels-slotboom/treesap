// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the `treesap::ABLPDEModel` class template.
 */

#pragma once

#include "PDEModel.hpp"
#include "boundary-conditions/DirichletBC.hpp"
#include "initial-conditions/ConstInit.hpp"
#include "pde-model/rhs-decorators/NoOpRHS.hpp"
#include "rhs-decorators/ABLDecorator.hpp"

namespace treesap {

/**
 * @brief Defines a PDE model with an absorbing boundary layer (ABL) decorator.
 * @tparam RHSType Undecorated right-hand side functor type.
 * @tparam InitType Initial condition functor type.
 * @tparam ABLProfileType Absorbing boundary layer profile type.
 * @note The `RHSType` template parameter should be *undecorated*; this class template handles the ABL decoration
 * internally.
 *
 * For ABL implementation details, see `treesap::ABLDecorator`.
 */
template <typename RHSType_, typename InitType_, typename ABLProfileType>
class ABLPDEModel : public PDEModel<ABLDecorator<RHSType_, ABLProfileType>, InitType_,
                                    DirichletBC<RHSType_::ncomp, RHSType_::ngrow>> {
  public:
    using Base = PDEModel<ABLDecorator<RHSType_, ABLProfileType>, InitType_,
                          DirichletBC<RHSType_::ncomp, RHSType_::ngrow>>; ///< Base class type.
    using RHSType =
        ABLDecorator<RHSType_, ABLProfileType>; ///< Type alias for the user's RHSType_ decorated by an ABLDecorator.
    using BCType = DirichletBC<RHSType_::ncomp, RHSType_::ngrow>; ///< Type alias for Dirichlet boundary conditions.
    using InitType = InitType_;                                   ///< Initial condition functor type.

  public:
    /**
     * @brief Initialize the absorbing boundary layer model.
     * @param comp_names Names of the components.
     * @param geom Domain geometry.
     * @param dt Time step width.
     * @param rhs Right-hand side model object.
     * @param abl_data Absorbing boundary layer configuration data.
     * @param init Initial condition object.
     */
    ABLPDEModel(amrex::Vector<std::string> comp_names, amrex::Geometry geom, amrex::Real dt, RHSType rhs,
                typename RHSType::ABLData abl_data, InitType init)
        : Base(std::move(comp_names), geom, dt, RHSType{std::move(rhs), geom, abl_data}, std::move(init),
               BCType{abl_data.target_values}) {}
};

static_assert(
    PDEModelConcept<ABLPDEModel<NoOpRHS<1, 1>, ConstInit<1>, decltype([](amrex::Real x) constexpr { return x; })>>);

} // namespace treesap