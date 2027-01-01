#pragma once

/**
 * @file
 * @brief Aliases for commonly used explicit Runge–Kutta schemes.
 *
 * Provides convenient names for frequently used Runge–Kutta methods,
 * implemented either directly or through the ChainRK scheme.
 */

#include "ChainRK.hpp"
#include "integrators/schemes/Euler.hpp"

namespace treesap {
namespace scheme {

/**
 * @brief First-order forward Euler method.
 *
 * Computes
 *
 * \f[
 * U_{n+1} = U_n + \Delta t\,F(t_n,U_n).
 * \f]
 */
template <typename PDEModelType> using RK1 = Euler<PDEModelType>;

/**
 * @brief Second-order explicit midpoint method.
 *
 * Evaluates the RHS at the midpoint of the time step:
 *
 * \f[
 * K_1 = F(t_n,U_n),
 * \f]
 * \f[
 * K_2 = F\left(t_n+\frac{\Delta t}{2},
 *              U_n+\frac{\Delta t}{2}K_1\right),
 * \f]
 * \f[
 * U_{n+1} = U_n+\Delta t\,K_2.
 * \f]
 */
template <typename PDEModelType>
using MidpointRK2 = ChainRK<PDEModelType, 2, //
                            {0.0, 0.5},      // alpha
                            {0.0, 1.0}       // beta
                            >;

/**
 * @brief Second-order Heun method (explicit trapezoidal rule).
 *
 * Evaluates the RHS at the beginning and end of the time step:
 *
 * \f[
 * K_1 = F(t_n,U_n),
 * \f]
 * \f[
 * K_2 = F(t_n+\Delta t,U_n+\Delta t\,K_1),
 * \f]
 * \f[
 * U_{n+1} = U_n+\frac{\Delta t}{2}(K_1+K_2).
 * \f]
 */
template <typename PDEModelType>
using HeunRK2 = ChainRK<PDEModelType, 2, //
                        {0.0, 1.0},      // alpha
                        {0.5, 0.5}       // beta
                        >;

/**
 * @brief Third-order explicit midpoint chain Runge–Kutta method.
 *
 * Uses three stages, with the second and third stages evaluated at the
 * same intermediate time:
 *
 * \f[
 * K_1 = F(t_n,U_n),
 * \f]
 * \f[
 * K_2 = F\left(t_n+\frac{2}{3}\Delta t,
 *              U_n+\frac{2}{3}\Delta t\,K_1\right),
 * \f]
 * \f[
 * K_3 = F\left(t_n+\frac{2}{3}\Delta t,
 *              U_n+\frac{2}{3}\Delta t\,K_2\right),
 * \f]
 * \f[
 * U_{n+1} = U_n+\Delta t
 * \left(\frac{1}{4}K_1+\frac{3}{8}K_2+\frac{3}{8}K_3\right).
 * \f]
 */
template <typename PDEModelType>
using MidpointRK3 = ChainRK<PDEModelType, 3,                  //
                            {0.0, 2.0 / 3.0, 2.0 / 3.0},      // alpha
                            {1.0 / 4.0, 3.0 / 8.0, 3.0 / 8.0} // beta
                            >;

/**
 * @brief Classical fourth-order Runge–Kutta method (RK4).
 *
 * Uses two midpoint evaluations, followed by an evaluation at the end
 * of the time step:
 *
 * \f[
 * K_1 = F(t_n,U_n),
 * \f]
 * \f[
 * K_2 = F\left(t_n+\frac{\Delta t}{2},
 *              U_n+\frac{\Delta t}{2}K_1\right),
 * \f]
 * \f[
 * K_3 = F\left(t_n+\frac{\Delta t}{2},
 *              U_n+\frac{\Delta t}{2}K_2\right),
 * \f]
 * \f[
 * K_4 = F(t_n+\Delta t,U_n+\Delta t\,K_3),
 * \f]
 * \f[
 * U_{n+1} = U_n+\frac{\Delta t}{6}
 * (K_1+2K_2+2K_3+K_4).
 * \f]
 */
template <typename PDEModelType>
using RK4 = ChainRK<PDEModelType, 4,                             //
                    {0.0, 0.5, 0.5, 1.0},                        // alpha
                    {1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0} // beta
                    >;

} // namespace scheme
} // namespace treesap