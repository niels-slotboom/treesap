// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides the `treesap::Integrator` base class template.
 */

#pragma once

#include "AMReX_REAL.H"
#include "HookManager.hpp"
#include "pde-model/PDEModelConcepts.hpp"
#include "util/ScopedTimer.hpp"

#include <AMReX.H>
#include <AMReX_BCRec.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_PhysBCFunct.H>
#include <stdexcept>

/**
 * @namespace treesap
 * @brief Contains all of the infrastructure provided by the TreESaP library.
 */
namespace treesap {

/**
 * @brief Abstract base class template managing time integration for a PDE model.
 * @tparam PDEModelType Type of the PDE model.
 *
 * This class defines the common interface and lifecycle of a time integrator,
 * independently of the particular integration scheme or the number of grid
 * levels being managed. Derived implementations are responsible for
 * initialising the simulation state and advancing it in time.
 *
 * The public `initialise()` and `step()` methods manage the integration
 * lifecycle, including profiling, timestep counting, simulation time, and
 * scheduled hook dispatch. The actual initialisation and time integration
 * procedures are delegated to the derived implementation through
 * `initialise_impl()` and `step_impl()`, respectively.
 *
 * A HookManager provides a common mechanism for registering callbacks that
 * execute at specified simulation steps or times. All registered hooks are
 * evaluated after initialisation and after each completed timestep. At each
 * dispatch, hooks receive the opportunity to inspect or operate on the
 * completed simulation state.
 *
 * The initialised state corresponds to step zero and time zero. After each
 * successful timestep, the step counter is incremented and the simulation
 * time is advanced by the timestep width returned by `step_impl()` before
 * hooks are dispatched.
 */
template <typename PDEModelType>
    requires PDEModelConcept<PDEModelType>
class Integrator {
  protected:
    static constexpr int ncomp = PDEModelType::ncomp; ///< Number of components.
    static constexpr int ngrow = PDEModelType::ngrow; ///< Ghost cell halo width.

    using RHSType = typename PDEModelType::RHSType;   ///< Right-hand side functor type.
    using InitType = typename PDEModelType::InitType; ///< Initial condition functor type.
    using BCType = typename PDEModelType::BCType;     ///< Boundary condition functor type.

  public:
    /**
     * @brief Construct a new Integrator object.
     * @param model_ PDE model instance.
     *
     * Takes ownership of the supplied PDE model instance, which provides the
     * equation system, initial conditions, boundary conditions, and associated
     * simulation parameters used by the derived integrator.
     */
    Integrator(PDEModelType model_) : model(std::move(model_)) {}

    // Delete copy semantics, default move semantics
    Integrator(Integrator& other) = delete;
    Integrator& operator=(Integrator& other) = delete;
    Integrator(Integrator&& other) = default;            ///< Default move constructor.
    Integrator& operator=(Integrator&& other) = default; ///< Default move assignment.

    /**
     * @brief Destroy the Integrator object.
     */
    virtual ~Integrator() = default;

    /**
     * @brief Register a callback to be executed according to a schedule.
     * @param schedule Scheduling policy determining when the callback runs.
     * @param callable Callback to execute when the schedule is satisfied.
     *
     * The schedule may be specified in terms of simulation steps or simulation
     * time. The callback is stored by the internal HookManager and evaluated
     * whenever the integrator dispatches its hooks.
     *
     * Hooks are dispatched after initialisation and after each completed
     * timestep. Consequently, callbacks observe the newly initialised or
     * advanced simulation state, together with its corresponding step count
     * and simulation time.
     */
    void registerHook(HookManager::Schedule schedule, std::function<void()>&& callable) {
        hooks.registerHook(schedule, std::move(callable));
    }

    /**
     * @brief Initialise the simulation state and dispatch scheduled hooks.
     *
     * Delegates the initialisation procedure to `initialise_impl()` and
     * measures its execution time. Once initialisation has completed, the
     * registered hooks are dispatched using the initial simulation step
     * (zero) and time (zero).
     *
     * This allows hooks scheduled for the initial state to execute before
     * the first timestep is taken.
     */
    void initialise(amrex::Real time_ = 0.0) {
        {
            ScopedTimer timer("Integrator::initialise() [INIT]");
            time = time_;
            initialise_impl();
            is_initialised = true;
        }
        {
            ScopedTimer timer("Integrator::initialise() [HOOKS]");
            hooks.dispatch(steps, time);
        }
    }

    /**
     * @brief Execute one timestep and dispatch scheduled hooks.
     *
     * Delegates the time integration procedure to `step_impl()`, which
     * advances the simulation state and returns the actual timestep width.
     * The step counter is then incremented and the simulation time advanced
     * by the returned timestep width.
     *
     * Once the timestep has completed and the simulation counters have been
     * updated, all registered hooks are evaluated. This ensures that
     * callbacks observe the newly computed state and its corresponding
     * simulation time.
     *
     * @note The actual timestep width is determined by the derived
     * implementation. For fixed-step schemes such as Euler and RK4, it will
     * typically equal `model.dt_hint()`, whereas adaptive schemes may choose
     * a different timestep width.
     */
    void step() {
        if (!is_initialised) [[unlikely]] {
            throw std::runtime_error("Integrator must be initialised before calling Integrator::step().");
        }
        {
            ScopedTimer timer("Integrator::step() [STEP]");
            amrex::Real delta_time = step_impl();
            steps++;
            time += delta_time;
        }
        {
            ScopedTimer timer("Integrator::step() [HOOKS]");
            hooks.dispatch(steps, time);
        }
    }

  public: // getters
    /**
     * @brief Returns a const reference to the PDE model.
     */
    const PDEModelType& get_model() { return model; }

    /**
     * @brief Returns the current simulation time.
     */
    amrex::Real get_time() { return time; }

    /**
     * @brief Returns the number of completed timesteps.
     */
    size_t get_steps() { return steps; }

  protected:
    /**
     * @brief Initialise the simulation state.
     *
     * Derived implementations must provide the initialisation procedure
     * appropriate to their state representation and level structure. This
     * typically involves evaluating the initial condition supplied by
     * `model` and populating the corresponding state containers.
     *
     * This method is called by `initialise()` before the initial hook
     * dispatch.
     */
    virtual void initialise_impl() = 0;

    /**
     * @brief Advance the simulation by one timestep.
     * @return Actual timestep width used by the integration procedure.
     *
     * Derived implementations must provide the time integration procedure,
     * advancing the simulation state according to their integration scheme.
     * The returned timestep width is used by `step()` to update the
     * simulation time before scheduled hooks are dispatched.
     */
    virtual amrex::Real step_impl() = 0;

  protected:
    PDEModelType model; ///< PDE model instance.

    size_t steps = 0;       ///< Number of completed time steps; initially zero.
    amrex::Real time = 0.0; ///< Current simulation time; initially zero.
    bool is_initialised = false;

    HookManager hooks; ///< Manager responsible for registering and dispatching scheduled callbacks.
};

} // namespace treesap
