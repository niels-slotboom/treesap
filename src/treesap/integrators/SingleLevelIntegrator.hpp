// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the partial implementation `treesap::SingleLevelIntegrator` of `treesap::Integrator`.
 */

#pragma once

#include "AMReX_MultiFab.H"
#include "Integrator.hpp"
#include "pde-model/PDEModelConcepts.hpp"
#include "util/export/SingleLevelPlotExporter.hpp"
#include <filesystem>
#include <optional>
namespace fs = std::filesystem;

namespace treesap {

/**
 * @brief Abstract base class for single-level time integration.
 *
 * Provides the state storage and grid infrastructure required to evolve a PDE model on a single grid level.
 * In particular, it constructs the box array and distribution mapping, manages the old and new state MultiFabs,
 * and provides routines for initialisation and boundary filling.
 *
 * The general integration lifecycle is defined by the parent `Integrator` class. This class implements that
 * lifecycle for a single-level grid, while leaving the actual time-integration scheme to derived classes.
 * These must implement `computeNextState()`, which advances the solution and returns the time-step width used.
 *
 * An optional plot exporter can be configured to write the solution at specified intervals.
 */
template <typename PDEModelType>
    requires PDEModelConcept<PDEModelType>
class SingleLevelIntegrator : public Integrator<PDEModelType> {
  protected:
    using Base = Integrator<PDEModelType>; ///< Type of the base class.

    using Base::ncomp; ///< Number of components.
    using Base::ngrow; ///< Ghost cell halo width.

    using typename Base::BCType;   ///< Boundary condition functor type.
    using typename Base::InitType; ///< Initial condition functor type.
    using typename Base::RHSType;  ///< Right-hand side functor type.

    using Base::model; ///< Base-owned model instance.
    using Base::steps; ///< Base-owned step count.
    using Base::time;  ///< Base-owned simulation time.

  public:
    /**
     * @brief Construct a single-level integrator for a PDE model.
     * @param model_ PDE model instance.
     * @param max_box_size Maximum box dimensions used to partition the computational domain.
     *
     * Constructs the box array from the model geometry, creates its distribution mapping, and allocates
     * the old and new state MultiFabs with the component count and ghost-cell width specified by the model.
     */
    SingleLevelIntegrator(PDEModelType model_, const amrex::IntVect& max_box_size)
        : Base(std::move(model_)), ba(makeBoxArray(model.get_geometry(), max_box_size)), dm(ba),
          state_current(ba, dm, ncomp, ngrow), state_next(ba, dm, ncomp, ngrow) {}

    /**
     * @brief Destroy the single-level integrator.
     */
    virtual ~SingleLevelIntegrator() = default;

    /**
     * @brief Configure the plot file exporter.
     * @param path Output directory path.
     * @param export_interval Number of steps between exports.
     *
     * Creates an exporter associated with the current state, model geometry, and component names.
     * Exporting is performed automatically by `pre_step()` at the configured interval.
     */
    void configureExporter(const fs::path& path, int export_interval) {
        exporter.emplace(state_current, model.get_geometry(), model.get_comp_names(), path, export_interval);
    }

    /**
     * @brief Returns a const reference to the current simulation state.
     *
     * The returned MultiFab is owned and managed by the integrator. Its contents
     * may only be modified by the integrator itself.
     *
     * By default, the state is returned as-is. If `fill_ghost_cells` is true, a
     * FillPatch operation is performed beforehand to fill the ghost cells at the
     * current simulation time.
     *
     * @param fill_ghost_cells Whether to fill the ghost cells before returning; defaults to `false`.
     * @return Const reference to the current state MultiFab.
     */
    const amrex::MultiFab& get_state(bool fill_ghost_cells = false) {
        if (fill_ghost_cells) {
            FillPatch(state_current, time);
        }
        return state_current;
    }

    /**
     * @brief Creates an independently allocated MultiFab with the same layout as the current simulation state.
     *
     * The returned MultiFab uses the same BoxArray and DistributionMapping as
     * the integrator's state, making it suitable for storing auxiliary data
     * associated with the simulation grid. It is not initialised with the
     * contents of the simulation state.
     *
     * The caller owns the returned MultiFab and is responsible for its lifetime.
     * This is intended, for example, for allocating persistent scratch storage
     * used by hooks or other user-defined operations.
     *
     * @param ncomp_ Number of components; defaults to the integrator's `ncomp`.
     * @param ngrow_ Number of ghost cells; defaults to `0`.
     * @return A newly allocated MultiFab compatible with the current state layout.
     */
    amrex::MultiFab make_scratch_multifab(int ncomp_ = ncomp, int ngrow_ = 0) const {
        return amrex::MultiFab(ba, dm, ncomp_, ngrow_);
    }

  protected:
    /**
     * @brief Initialise the single-level solution.
     *
     * Evaluates the model's initial-condition functor at the centre of each valid grid cell and stores
     * the resulting component values in `state_current`. The initial-condition functor is copied from the
     * PDE model and evaluated independently for each component.
     */
    void initialise_impl() override {
        InitType init = model.get_init();
        const amrex::Geometry& geom = model.get_geometry();
        amrex::GpuArray<amrex::Real, 3> dx = geom.CellSizeArray();
        amrex::GpuArray<amrex::Real, 3> lo = geom.ProbLoArray();
        auto domain = geom.Domain();

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            for (amrex::MFIter mfi(state_current, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                amrex::Box box = mfi.tilebox();
                amrex::Array4<amrex::Real> arr = state_current.array(mfi);
                amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    amrex::Real x = lo[0] + (i - domain.smallEnd(0) + 0.5) * dx[0];
                    amrex::Real y = lo[1] + (j - domain.smallEnd(1) + 0.5) * dx[1];
                    amrex::Real z = lo[2] + (k - domain.smallEnd(2) + 0.5) * dx[2];

                    static_for<ncomp>([=] AMREX_GPU_DEVICE<int comp>() {
                        arr(i, j, k, comp) = init.template operator()<comp>(x, y, z);
                    });
                });
            }
        }

        FillPatch(state_current, time);
    }

    /**
     * @brief Advance the solution by one time step.
     * @return Width of the time step actually taken.
     *
     * Exports the current solution if an exporter has been configured and an export is due.
     * Then fills the ghost cells of `state_current`, exchanging data between neighbouring boxes
     * and applying the model's physical boundary conditions.
     *
     * Delegates the update to `computeNextState()`, passing the time-step hint supplied by the PDE
     * model. The newly computed solution is written into `state_next`. The returned time-step width
     * is used by the parent `Integrator` to update the simulation time.
     *
     * Finally, swaps `state_current` and `state_next`, making the newly computed solution the
     * current state for the next time step.
     */
    amrex::Real step_impl() final override {
        if (exporter) {
            exporter->exportIfNecessary(steps, time);
        }

        amrex::Real dt = computeNextState(model.dt_hint());
        FillPatch(state_next, time);

        std::swap(state_current, state_next);

        return dt;
    }

    /**
     * @brief Compute the new solution from the current state.
     * @param dt_hint Suggested time-step width supplied by the PDE model.
     * @return Width of the time step actually taken.
     *
     * Derived classes implement this method to advance the solution according to their
     * time-integration scheme, writing the result into `state_next`. The returned value specifies
     * the time interval covered by that update and need not equal `dt_hint` for schemes that
     * dynamically adjust the time-step width.
     *
     * For fixed-step schemes such as `SingleLevelEulerIntegrator` and `SingleLevelRK4Integrator`, the returned
     * width will typically equal `dt_hint`. Adaptive schemes, such as Dormand-Prince, may return a different value.
     */
    virtual amrex::Real computeNextState(amrex::Real dt_hint) = 0;

    /**
     * @brief Fill the ghost cells of a MultiFab.
     * @param mf MultiFab whose ghost cells are to be filled.
     * @param time_ Simulation time at which the boundary conditions are evaluated.
     *
     * Uses `amrex::FillPatchSingleLevel` to exchange data between neighbouring boxes and fill
     * physical boundaries using the boundary-condition functor provided by the PDE model,
     * `model.get_bc()`.
     */
    void FillPatch(amrex::MultiFab& mf, amrex::Real time_) {
        ScopedTimer timer("Integrator::FillPatch()");
        amrex::Vector<amrex::MultiFab*> src{&mf};
        amrex::Vector<amrex::Real> times{time_};

        amrex::GpuBndryFuncFab<BCType> gpu_bndry_func(model.get_bc());
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<BCType>> phys_bc(model.get_geometry(), model.get_bc_recs(),
                                                                   gpu_bndry_func);

        amrex::FillPatchSingleLevel(mf, time_, src, times, 0, 0, ncomp, model.get_geometry(), phys_bc, 0);
    }

  private:
    /**
     * @brief Create a box array covering the computational domain.
     * @param geom Domain geometry.
     * @param max_box_size  Maximum box dimensions used to partition the computational domain.
     * @return Box array covering the domain, partitioned according to `max_box_size`.
     */
    static amrex::BoxArray makeBoxArray(const amrex::Geometry& geom, const amrex::IntVect& max_box_size) {
        amrex::BoxArray result(geom.Domain());
        result.maxSize(max_box_size);
        return result;
    }

  protected:
    amrex::BoxArray ba;            ///< Box array defining the spatial partition of the domain.
    amrex::DistributionMapping dm; ///< Distribution of boxes across processes.

    amrex::MultiFab state_current; ///< Solution state at the beginning of the current time step.
    amrex::MultiFab state_next;    ///< Solution state being computed for the next time step.

  private:
    std::optional<SingleLevelPlotExporter> exporter = std::nullopt; ///< Optional plot file exporter.
};

} // namespace treesap