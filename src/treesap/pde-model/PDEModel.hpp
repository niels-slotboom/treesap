// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the `treesap::ABLPDEModel` class template.
 */

#pragma once

#include "AMReX_BCRec.H"
#include "AMReX_BC_TYPES.H"

#include "AMReX_Geometry.H"
#include "PDEModelConcepts.hpp"
#include "boundary-conditions/NoOpBC.hpp"
#include "initial-conditions/ConstInit.hpp"
#include "rhs-decorators/NoOpRHS.hpp"

namespace treesap {

/**
 * @brief Hold the components that define a partial differential equation model.
 * @tparam RHSType Right-hand side functor type.
 * @tparam InitType Initial condition functor type.
 * @tparam BCType Boundary condition functor type.
 *
 * The right-hand side (RHS) functor is expected to implement the functional \f$F\f$ of the PDE recast into the
 * first-order-in-time form
 * \f[
 *      \partial_t \Phi = F(\Phi,t),
 * \f]
 * where \f$t\f$ is the time variable and \f$\Phi\f$ the state vector of the evolved fields.
 */
template <typename RHSType_, typename InitType_, typename BCType_ = NoOpBC<RHSType_::ncomp, RHSType_::ngrow>>
    requires RHSConcept<RHSType_> && BCConcept<BCType_> && InitConcept<InitType_>
class PDEModel {
  public: // forward constants and types
    /// Number of field components in \f$\Phi\f$
    static constexpr int ncomp = RHSType_::ncomp;

    /// Number of ghost cells.
    static constexpr int ngrow = RHSType_::ngrow;

    /// Right-hand side functor type.
    using RHSType = RHSType_;

    /// Initial condition functor type.
    using InitType = InitType_;

    /// Boundary condition functor type.
    using BCType = BCType_;

    // check if the template parameters are compatible
    static_assert(InitType_::ncomp == ncomp);
    static_assert(BCType_::ncomp == ncomp);
    static_assert(BCType_::ngrow == ngrow);

  public:
    // generic interface to initialise and retrieve the members of the collection of things constituting a PDEModel

    /**
     * @brief Initialize the model container.
     * @param comp_names Names of the components.
     * @param geom Domain geometry.
     * @param cfl_factor The CFL proportionality factor \f$a\f$ in \f$\Delta t = a\Delta x^k\f$.
     * @param cfl_exponent The CFL exponent \f$k\f$ in \f$\Delta t = a\Delta x^k\f$.
     * @param rhs Right-hand side functor object.
     * @param init Initial condition functor object.
     * @param bc Boundary condition functor object.
     * @param bc_recs Boundary condition records.
     */
    PDEModel(amrex::Vector<std::string> comp_names, amrex::Geometry geom, amrex::Real cfl_factor, int cfl_exponent,
             RHSType_ rhs, InitType_ init, BCType_ bc = BCType_{},
             amrex::Vector<amrex::BCRec> bc_recs = amrex::Vector<amrex::BCRec>(
                 ncomp,
                 amrex::BCRec(AMREX_D_DECL(amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir),
                              AMREX_D_DECL(amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir))))
        : comp_names(std::move(comp_names)), geom(std::move(geom)), cfl_factor(cfl_factor), cfl_exponent(cfl_exponent),
          rhs(std::move(rhs)), init(std::move(init)), bc(std::move(bc)), bc_recs(std::move(bc_recs)) {}

    /**
     * @brief Get the right-hand side functor object.
     * @return Reference to the right-hand side functor object.
     */
    const RHSType_& get_rhs() const { return rhs; }

    /**
     * @brief Get the initial condition functor object.
     * @return Reference to the initial condition functor object.
     */
    const InitType_& get_init() const { return init; }

    /**
     * @brief Get the boundary condition functor object.
     * @return Reference to the boundary condition functor object.
     */
    const BCType_& get_bc() const { return bc; }

    /**
     * @brief Get the boundary condition records.
     * @return Reference to the boundary condition records.
     */
    const amrex::Vector<amrex::BCRec>& get_bc_recs() const { return bc_recs; }

    /**
     * @brief Get the domain geometry.
     * @return Reference to the domain geometry.
     */
    const auto& get_geometry() const { return geom; }

    /**
     * @brief Get the component names.
     * @return Reference to the vector of component names.
     */
    const auto& get_comp_names() const { return comp_names; }

    /**
     * @brief Get the CFL exponent.
     * @return The CFL exponent.
     */
    int get_cfl_exponent() const { return cfl_exponent; }

    /**
     * @brief Get a hint for the timestep dt.
     * @return The suggested timestep size.
     * @note The reason this is referred to as a hint is that certain integration schemes like Dormand-Prince scale the
     * timestep internally. For the TreESaP implementations of Euler and RK4, the dt_hint is used as the timestep width
     * directly. The return value is computed as
     * \f[
     *     \Delta t = \texttt{cfl_factor} \cdot \text{min}(\Delta x, \Delta y, \Delta z)^]texttt{cfl_exponent}.
     * \f]
     */
    amrex::Real dt_hint(const amrex::Geometry& geom) const {
        amrex::Real min_dx = std::min(geom.CellSize(0), std::min(geom.CellSize(1), geom.CellSize(2)));
        return cfl_factor * std::pow(min_dx, cfl_exponent);
    }

    /**
     * @brief Convenience overload for `dt_hint(const amrex::Geometry& geom)` which uses the domain geometry from
     * `get_geometry()`.
     */
    amrex::Real dt_hint() const { return dt_hint(geom); }

  protected:
    amrex::Vector<std::string> comp_names; ///< Names of the components.
    amrex::Geometry geom;                  ///< Domain geometry.
    amrex::Real cfl_factor;                ///< CFL factor.
    int cfl_exponent;                      ///< CFL exponent.

    RHSType rhs;                         ///< Right-hand side object.
    InitType init;                       ///< Initial condition object.
    BCType bc;                           ///< Boundary condition object.
    amrex::Vector<amrex::BCRec> bc_recs; ///< Boundary condition records.
};

static_assert(PDEModelConcept<PDEModel<NoOpRHS<1, 1>, ConstInit<1>>>);

} // namespace treesap