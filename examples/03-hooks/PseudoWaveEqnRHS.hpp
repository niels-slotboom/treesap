// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

// AMReX includes
#include <AMReX_GpuQualifiers.H>

// TreESaP includes
#include "pde-model/PDEModelConcepts.hpp"
#include "stencil/tensor_stencil.hpp"
#include "tensor/tensor_operations.hpp"

// our files
#include "aliases.hpp"

namespace sim {

template <int ngrow_> struct PseudoWaveEqnRHS {
    static constexpr int ncomp = sim::ncomp; ///< Number of components.
    static constexpr int ngrow = ngrow_;     ///< Ghost cell halo width.

    struct Workspace {};

    template <int comp>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
    operator()(const amrex::IntVect idx, amrex::Real t, const amrex::Array4<const amrex::Real>& arr,
               const amrex::GeometryData& geom, Workspace& workspace) const {
        // import namespaces for concise code
        using namespace treesap;
        using namespace stencil;
        using namespace tensor;

        // instantiate vector aliases
        UAliasType u{{arr}};
        VAliasType v{{arr}};

        // evaluate the right-hand side component
        if constexpr (u.contains(comp)) { // u RHS
            constexpr auto restored = u.restore_absolute(comp);
            constexpr int a = restored[0];
            return v(idx, {a});
        } else if constexpr (v.contains(comp)) { // v RHS
            constexpr auto restored = v.restore_absolute(comp);
            constexpr int a = restored[0];
            return contract([&]<int b>() { return derivative<2, {a, b}, ngrow>(u, {b}, idx, geom); });
        } else { // fallback, should never be reached
            return NAN;
        }
    }
};

static_assert(treesap::RHSConcept<PseudoWaveEqnRHS<1>>);
} // namespace sim