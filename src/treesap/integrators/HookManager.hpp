
// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides `treesap::HookManager`, `treesap::HookManager::Hook`, `treesap::HookManager::StepSchedule` and
 * `treesap::HookManager::TimeSchedule`.
 */

#pragma once

#include <AMReX_REAL.H>

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace treesap {

/**
 * @brief Manages hook scheduled according to simulation steps or time.
 *
 * HookManager provides a common mechanism for executing user-defined callbacks
 * at specified points during a simulation. Each hook consists of a callable
 * and a schedule that determines when the callable should be executed.
 *
 * Two scheduling mechanisms are supported:
 * - StepSchedule: dispatches hooks at specified integer simulation steps.
 * - TimeSchedule: dispatches hooks when the simulation time reaches specified
 *   time intervals.
 *
 * Hooks are evaluated in their registration order whenever dispatch() is called.
 * A hook whose schedule is satisfied is executed exactly once per dispatch()
 * invocation, regardless of how many scheduled occurrences have become due.
 *
 * The manager does not determine when dispatch() is called. That is the
 * responsibility of the owning integrator, which typically dispatches hooks
 * after initialisation and after completing each time step.
 */
class HookManager {
  public:
    /**
     * @brief Schedule a hook according to the simulation step.
     *
     * A hook is eligible for execution at integer simulation steps
     *
     *     start, start + interval, start + 2 * interval, ...
     *
     * provided that the step is strictly less than end. Both start and end
     * are expressed as simulation step indices, with start inclusive and
     * end exclusive.
     *
     * For example, an interval of 3 with start = 2 and end = 11 schedules
     * execution at steps 2, 5, and 8.
     *
     * The schedule is stateless: whether a hook is due depends only on the
     * current step and the configured scheduling parameters.
     */
    struct StepSchedule {
        /**
         * @brief Constructs a `StepSchedule`.
         * @param interval_ Execution interval, defaults to 1.
         * @param start_ First execution step, defaults to 0.
         * @param end_ Exclusive execution end step, defaults to the largest possible `size_t`.
         */
        StepSchedule(size_t interval_ = 1, size_t start_ = 0, size_t end_ = std::numeric_limits<size_t>::max())
            : interval(interval_), start(start_), end(end_) {

            if (interval == 0) {
                throw std::invalid_argument("StepSchedule: interval must be positive.");
            }

            if (end < start) {
                throw std::invalid_argument("StepSchedule: end must not precede start.");
            }
        }

        size_t interval; ///< Dispatch interval; Executions at first step with step == start, start + interval,
                         ///< start + 2 * interval, ...
        size_t start;    ///< Inclusive start of dispatch schedule.
        size_t end;      ///< Exclusive end of dispatch schedule.

        /**
         * @brief Decides whether the callable should be dispatched based on the schedule parameters.
         * @param step Current simulation step.
         * @return true if callable should be dispatched, false otherwise.
         */
        bool shouldDispatch(size_t step) const { return step >= start && step < end && (step - start) % interval == 0; }
    };

    /**
     * @brief Schedule a hook according to simulation time.
     *
     * A hook becomes eligible for execution whenever the simulation time
     * reaches or exceeds one of the scheduled times
     *
     *     start, start + interval, start + 2 * interval, ...
     *
     * provided that the scheduled time is strictly less than end. The
     * interval, start, and end are expressed in the simulation's time units.
     *
     * Unlike StepSchedule, TimeSchedule maintains internal state to keep
     * track of the next scheduled occurrence. This is necessary because
     * simulation time generally advances in discrete timesteps, which need
     * not coincide with the requested scheduling times.
     *
     * If a timestep advances past several scheduled occurrences, the hook
     * is dispatched only once. All occurrences reached by that timestep
     * are consumed, and the next dispatch is scheduled for the first
     * occurrence strictly later than the current simulation time.
     *
     * For example, with interval = 0.1 and start = 0.0, a timestep that
     * advances the simulation time from 0.05 to 0.35 triggers the hook
     * once, rather than three times.
     */
    struct TimeSchedule {
        /**
         * @brief Constructs a `TimeSchedule`.
         * @param interval_ Execution interval, defaults to 1.
         * @param start_ Time of first execution, defaults to 0.
         * @param end_ Exclusive execution end time, defaults to the largest possible `amrex::Real`.
         */
        TimeSchedule(amrex::Real interval_ = 1.0, amrex::Real start_ = 0.0,
                     amrex::Real end_ = std::numeric_limits<amrex::Real>::max())
            : interval(interval_), start(start_), end(end_) {

            if (!std::isfinite(interval) || interval <= 0.0) {
                throw std::invalid_argument("TimeSchedule: interval must be positive and finite.");
            }

            if (!std::isfinite(start)) {
                throw std::invalid_argument("TimeSchedule: start must be finite.");
            }

            if (!std::isfinite(end) || end < start) {
                throw std::invalid_argument("TimeSchedule: end must be finite and not precede start.");
            }
        }

        amrex::Real interval; ///< Dispatch interval; Executions at first step with time > start, start + interval,
                              ///< start + 2 * interval, ...
        amrex::Real start;    ///< Inclusive start of dispatch schedule.
        amrex::Real end;      ///< Exclusive end of dispatch schedule.

        /**
         * @brief Decides whether the callable should be dispatched based on the schedule parameters.
         * @param time Current simulation time.
         * @return true if callable should be dispatched, false otherwise.
         */
        bool shouldDispatch(amrex::Real time) {
            if (time < start)
                return false;

            const amrex::Real next = start + static_cast<amrex::Real>(occurrences) * interval;

            if (next >= end || time < next)
                return false;

            do {
                if (occurrences == std::numeric_limits<size_t>::max())
                    break;

                occurrences++;

                const amrex::Real following = start + static_cast<amrex::Real>(occurrences) * interval;

                if (following > time || following >= end)
                    break;

            } while (true);

            return true;
        }

      private:
        // Number of scheduled occurrences already consumed. Initially zero,
        // so the first scheduled time is start + 0 * interval = start.
        size_t occurrences = 0;
    };

    /// Variant holding either a step-based or time-based scheduling policy.
    using Schedule = std::variant<StepSchedule, TimeSchedule>;

    /**
     * @brief Represents a callback together with its scheduling policy.
     *
     * A Hook owns both its schedule and callable. The schedule is evaluated
     * whenever the manager dispatches its hooks; the callable is invoked only
     * when the schedule indicates that an execution is due.
     *
     * The callable takes no arguments. Simulation state and other required
     * data can instead be accessed through a captured reference or pointer.
     */
    class Hook {
      public:
        /**
         * @brief Construct a hook from a schedule and callback.
         * @param schedule_ Scheduling policy determining when the callback runs.
         * @param callable_ Callback to execute when the schedule is satisfied.
         *
         * An empty callback is rejected because it cannot be meaningfully
         * dispatched.
         */
        Hook(Schedule schedule_, std::function<void()>&& callable_)
            : schedule(std::move(schedule_)), callable(std::move(callable_)) {

            if (!callable) {
                throw std::invalid_argument("Hook: callable must not be empty.");
            }
        }

        /**
         * @brief Execute the callback if its schedule is satisfied.
         * @param step Current simulation step.
         * @param time Current simulation time.
         *
         * The active scheduling policy is selected using std::visit. Only the
         * corresponding quantity (step or time) is passed to the schedule.
         * If the schedule indicates that an execution is due, the stored
         * callback is invoked.
         */
        void dispatchIfNecessary(size_t step, amrex::Real time) {
            const bool dispatch_necessary = std::visit(
                [step, time](auto& schedule) {
                    return [&]() {
                        if constexpr (std::is_same_v<std::decay_t<decltype(schedule)>, StepSchedule>) {
                            return schedule.shouldDispatch(step);
                        } else {
                            return schedule.shouldDispatch(time);
                        }
                    }();
                },
                schedule);

            if (dispatch_necessary)
                callable();
        }

      private:
        Schedule schedule;              ///< Scheduling policy associated with this hook.
        std::function<void()> callable; ///< Callback executed when the schedule is satisfied.
    };

    HookManager() = default;

    /**
     * @brief Dispatch all registered hooks whose schedules are satisfied.
     * @param step Current simulation step.
     * @param time Current simulation time.
     *
     * Hooks are evaluated in the order in which they were registered.
     * Each hook independently checks its schedule and executes its callback
     * if necessary. A callback is invoked at most once during a single call
     * to dispatch().
     *
     * The manager does not modify the simulation step or time, nor does it
     * impose any particular policy on when dispatch() should be called.
     */
    void dispatch(size_t step, amrex::Real time) {
        for (auto& hook : hooks) {
            hook.dispatchIfNecessary(step, time);
        }
    }

    /**
     * @brief Register a new callback with the manager.
     * @param schedule Scheduling policy determining when the callback runs.
     * @param callable Callback to execute when the schedule is satisfied.
     *
     * The schedule and callable are moved into the manager, which takes
     * ownership of the resulting Hook. Hooks are evaluated in registration
     * order and remain registered until the manager is destroyed.
     *
     * The callable must be non-empty. The supplied schedule must also satisfy
     * the validation requirements of its corresponding schedule type.
     */
    void registerHook(Schedule schedule, std::function<void()>&& callable) {
        hooks.emplace_back(std::move(schedule), std::move(callable));
    }

  private:
    // Contiguous storage preserves registration order and makes dispatch
    // inexpensive for the typically small number of registered hooks.
    std::vector<Hook> hooks;
};

} // namespace treesap
