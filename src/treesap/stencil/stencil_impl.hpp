// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Provides private implementations for compile-time unrolled finite-difference stencil weights and derivative
 * operators for AMReX arrays, including grid-spacing scaling.
 */

#pragma once
#include <AMReX.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Geometry.H>

#include "util/IndexArray.hpp"
#include "util/cexprmath.hpp"

#include <cstdint>
#include <type_traits>
#include <utility>

namespace treesap {

namespace stencil {
/// Named shorthands for directions in \f$d=3\f$; `dir::x = 0`, `dir::y = 1` and `dir::z = 2`.
enum dir : int { x = 0, y = 1, z = 2 };
} // namespace stencil

/**
 * @brief Provides implementations for finite-difference stencils.
 */
namespace stencil_impl {

/**
 * @namespace treesap::stencil_impl::weights
 * @brief Defines `constexpr`-evaluable functions to compute finite-difference stencil weights/coefficients for
 * arbitrary stencil widths, for centred first-, second- and third-derivative stencils.
 *
 * The coefficients are one-dimensional and can be used to construct both unmixed and mixed derivatives.
 *
 * The mathematical expressions for the stencil coefficients are taken from
 * [Wikipedia: Finite difference coefficient](https://en.wikipedia.org/wiki/Finite_difference_coefficient).
 */
namespace weights {
/**
 * @brief Implements weights for first-order derivative stencils with width `2 * ngrow + 1`, at offset away from center
 * point.
 * @tparam ngrow The amount of neighbours in either direction; the stencil width is `2 * ngrow + 1`, centered around
 * `offset = 0`.
 * @param offset The offset away from the central cell.
 * @note This function is `constexpr` evaluable.
 *
 * The evaluated expression is
 * \f[
 *      \begin{cases}
 *           0, & p = 0,\\ \\
 *           \displaystyle\frac{(-1)^{p+1}(n!)^2}{p(n-p)!(n+p)!},&\quad p \neq 0,\\
 *      \end{cases}
 * \f]
 * where \f$n=\f$`ngrow` and \f$p=\f$`offset`.
 */
template <int ngrow> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::Real first(int offset) {
    static_assert(ngrow > 0, "ngrow needs to be at least 1 to evaluate first derivatives");

    using namespace cexprmath;
    int n = ngrow;
    int k = offset;
    int k_abs = (k > 0) ? k : -k;

    if (offset == 0)
        return 0;

    std::int64_t num = alternating_sign(k_abs + 1) * power(factorial(n), 2);
    std::int64_t denom = k_abs * factorial(n - k_abs) * factorial(n + k_abs);
    double w = static_cast<double>(num) / static_cast<double>(denom);
    return static_cast<amrex::Real>((k > 0) ? w : -w);
}

/**
 * @brief Implements weights for unmixed second-order derivative stencils with width `2 * ngrow + 1`, at `offset` away
 * from center point.
 * @tparam ngrow The amount of neighbours in either direction; the stencil width is `2 * ngrow + 1`, centered around
 * `offset = 0`.
 * @param offset The offset away from the central cell.
 * @note This function is `constexpr` evaluable.
 *
 * The evaluated expression is
 * \f[
 *      \begin{cases}
 *           -2 H_{n,2}, & p = 0,\\ \\
 *           \displaystyle\frac{2(-1)^{p+1}(n!)^2}{p^2(n-p)!(n+p)!},&\quad p \neq 0,\\
 *      \end{cases}
 * \f]
 * where \f$n=\f$`ngrow`, \f$p=\f$`offset` and \f$H_{n,m}\f$ are the generalised harmonic numbers (see @ref
 * treesap::cexprmath::generalised_harmonic_number).
 */
template <int ngrow> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::Real second(int offset) {
    static_assert(ngrow > 0, "ngrow needs to be at least 1 to evaluate second derivatives");

    using namespace cexprmath;
    int n = ngrow;
    int k = (offset > 0) ? offset : -offset;

    if (offset == 0)
        return -2.0 * generalised_harmonic_number(n, 2);

    std::int64_t num = 2 * alternating_sign(k + 1) * power(factorial(n), 2);
    std::int64_t denom = k * k * factorial(n - k) * factorial(n + k);
    return static_cast<amrex::Real>(static_cast<double>(num) / static_cast<double>(denom));
}

/**
 * @brief Implements weights for unmixed third-order derivative stencils with width `2 * ngrow + 1`, at `offset` away
 * from center point.
 * @tparam ngrow The amount of neighbours in either direction; the stencil width is `2 * ngrow + 1`, centered around
 * `offset = 0`.
 * @param offset The offset away from the central cell.
 * @note This function is `constexpr` evaluable.
 *
 * The evaluated expression is
 * \f[
 *      \begin{cases}
 *           0, & p = 0,\\ \\
 *           \displaystyle\frac{3!(-1)^{p+1}(n!)^2}{p^3(n-p)!(n+p)!}(1-p^2 H_{n,2}),&\quad p \neq 0,\\
 *      \end{cases}
 * \f]
 * where \f$n=\f$`ngrow` and \f$p=\f$`offset` and \f$H_{n,m}\f$ are the generalised harmonic numbers (see @ref
 * treesap::cexprmath::generalised_harmonic_number).
 */
template <int ngrow> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::Real third(int offset) {
    static_assert(ngrow > 1, "ngrow needs to be at least 2 to evaluate third derivatives");

    using namespace cexprmath;
    int n = ngrow;
    int k = offset;
    int k_abs = (k > 0) ? k : -k;

    if (offset == 0)
        return 0;

    std::int64_t num = 6 * alternating_sign(k_abs + 1) * power(factorial(n), 2);
    std::int64_t denom = power(k_abs, 3) * factorial(n - k_abs) * factorial(n + k_abs);
    double w = ((1.0 - static_cast<double>(k_abs * k_abs) * generalised_harmonic_number(n, 2)) *
                static_cast<double>(num) / static_cast<double>(denom));
    return static_cast<amrex::Real>((k > 0) ? w : -w);
}
} // namespace weights

// --- --- --- FUNDAMENTAL DERIVATIVE STENCIL TEMPLATES --- --- ---
/// Helper variable template to trigger static assertions for invalid derivative configurations.
template <int ngrow> constexpr bool always_false = false;

/**
 * @brief Base template for derivative_impl struct.
 * @tparam order Number of directional derivatives, corresponding to the derivative order.
 * @tparam directions Compile-time array specifying the directions along which the derivatives are taken, with
 * `x = 0`, `y = 1` and `z = 2`. Its size is determined by `order`.
 * @tparam ngrow Amount of neighbour cells in either direction away from the center.
 * @tparam apply_grid_scaling Whether to apply the inverse grid-spacing factors to the stencil result.
 * @tparam ArrayType Datatype of the array to evaluate the stencil on.
 *
 * This primary template triggers a compile-time error for unsupported derivative configurations. Implementations for
 * first-, second- and third-order derivatives are provided through partial specialisations.
 *
 * The implementation of derivative stencils is deferred to this struct template because function templates do not
 * allow partial template specialisation.
 */
template <int order, IndexArray<order> directions, int ngrow, bool apply_grid_scaling, typename ArrayType>
struct derivative_impl {
    static_assert(always_false<ngrow>,
                  "No stencil::derivative implementation available for requested template parameters");
    /**
     * @brief Base evaluation fallback function.
     * @param i Grid cell index in \f$x\f$-direction.
     * @param j Grid cell index in \f$y\f$-direction.
     * @param k Grid cell index in \f$z\f$-direction.
     * @param comp Component index in the MultiFab component range.
     * @param arr Reference to the array to evaluate the stencil on.
     * @param geom GPU-safe domain geometry data used to determine grid scaling factors.
     * @return Zero.
     *
     * @note This function should never be called. The primary template triggers a compile-time error for unsupported
     * configurations, so this function exists only to provide a common interface.
     *
     * The implementation of derivative stencils is deferred to this struct template because function templates do not
     * allow partial template specialisation.
     */
    static AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::remove_cv_t<ArrayType>
    eval(int i, int j, int k, int comp, const amrex::Array4<ArrayType>& arr, const amrex::GeometryData& geom) {
        return 0;
    }
};

// --- FIRST DERIVATIVES ---
/**
 * @brief Implementation struct for compile-time unrolled first-order derivative stencils.
 * @tparam directions Compile-time array containing the single direction along which the derivative is taken.
 * @tparam ngrow Amount of neighbour cells used in either direction away from the center.
 * @tparam apply_grid_scaling Whether to apply the inverse grid-spacing factor to the stencil result.
 * @tparam ArrayType Datatype of the array to evaluate the stencil on.
 *
 * The implementation of derivative stencils is deferred to this struct template because function templates do not
 * allow partial template specialisation.
 */
template <IndexArray<1> directions, int ngrow, bool apply_grid_scaling, typename ArrayType>
struct derivative_impl<1, directions, ngrow, apply_grid_scaling, ArrayType> {
    static constexpr int dir = directions[0]; ///< Explicitly extracted derivative direction.

    static_assert(dir >= 0 && dir <= 2);

    /**
     * @brief Compile-time unrolled first-order derivative evaluation function.
     * @param i Grid cell index in \f$x\f$-direction.
     * @param j Grid cell index in \f$y\f$-direction.
     * @param k Grid cell index in \f$z\f$-direction.
     * @param comp Component index in the MultiFab component range.
     * @param arr Reference to the array to evaluate the stencil on.
     * @param geom GPU-safe domain geometry data used to determine grid scaling factors.
     * @return Finite-difference stencil approximation of the first derivative of `arr[comp]` along `dir` at `(i,j,k)`.
     *
     * The implementation of derivative stencils is deferred to this struct template because function templates do not
     * allow partial template specialisation.
     */
    static AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::remove_cv_t<ArrayType>
    eval(int i, int j, int k, int comp, const amrex::Array4<ArrayType>& arr, const amrex::GeometryData& geom) {
        constexpr int i_offset = (dir == stencil::dir::x);
        constexpr int j_offset = (dir == stencil::dir::y);
        constexpr int k_offset = (dir == stencil::dir::z);

        std::remove_cv_t<ArrayType> stencil = 0.0;
#pragma unroll
        for (int s = 1; s <= ngrow; ++s) {
            stencil += weights::first<ngrow>(s) * (arr(i + s * i_offset, j + s * j_offset, k + s * k_offset, comp) -
                                                   arr(i - s * i_offset, j - s * j_offset, k - s * k_offset, comp));
        }
        if constexpr (apply_grid_scaling) {
            amrex::Real grid_fac = amrex::Real(1.0) / geom.CellSize(dir);
            return grid_fac * stencil;
        } else {
            return stencil;
        }
    }
};

// --- SECOND DERIVATIVES ---
/**
 * @brief Implementation struct for compile-time unrolled second-order derivative stencils.
 * @tparam directions Compile-time array containing the two directions along which the derivatives are taken.
 * @tparam ngrow Amount of neighbour cells used in either direction away from the center.
 * @tparam apply_grid_scaling Whether to apply the inverse grid-spacing factors to the stencil result.
 * @tparam ArrayType Datatype of the array to evaluate the stencil on.
 *
 * The implementation of derivative stencils is deferred to this struct template because function templates do not
 * allow partial template specialisation.
 */
template <IndexArray<2> directions, int ngrow, bool apply_grid_scaling, typename ArrayType>
struct derivative_impl<2, directions, ngrow, apply_grid_scaling, ArrayType> {
    static constexpr int dir0 = directions[0]; ///< Explicitly extracted derivative direction.
    static constexpr int dir1 = directions[1]; ///< Explicitly extracted derivative direction.

    static_assert(dir0 >= 0 && dir0 <= 2);
    static_assert(dir1 >= 0 && dir1 <= 2);

    /**
     * @brief Compile-time unrolled second-order derivative evaluation function.
     * @param i Grid cell index in \f$x\f$-direction.
     * @param j Grid cell index in \f$y\f$-direction.
     * @param k Grid cell index in \f$z\f$-direction.
     * @param comp Component index in the MultiFab component range.
     * @param arr Reference to the array to evaluate the stencil on.
     * @param geom GPU-safe domain geometry data used to determine grid scaling factors.
     * @return Finite-difference stencil approximation of the second derivative of `arr[comp]` along `dir0, dir1` at
     * `(i, j, k)`.
     *
     * The implementation of derivative stencils is deferred to this struct template because function templates do not
     * allow partial template specialisation.
     */
    static AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::remove_cv_t<ArrayType>
    eval(int i, int j, int k, int comp, const amrex::Array4<ArrayType>& arr, const amrex::GeometryData& geom) {
        if constexpr (dir0 == dir1) { // unmixed derivative
            constexpr int i_offset = (dir0 == stencil::dir::x);
            constexpr int j_offset = (dir0 == stencil::dir::y);
            constexpr int k_offset = (dir0 == stencil::dir::z);

            std::remove_cv_t<ArrayType> stencil = weights::second<ngrow>(0) * arr(i, j, k, comp);
#pragma unroll
            for (int s = 1; s <= ngrow; ++s) {
                stencil +=
                    weights::second<ngrow>(s) * (arr(i + s * i_offset, j + s * j_offset, k + s * k_offset, comp) +
                                                 arr(i - s * i_offset, j - s * j_offset, k - s * k_offset, comp));
            }

            if constexpr (apply_grid_scaling) {
                amrex::Real grid_fac = amrex::Real(1.0) / (geom.CellSize(dir0) * geom.CellSize(dir1));
                return grid_fac * stencil;
            } else {
                return stencil;
            }
        } else {
            constexpr int i_offset = (dir0 == stencil::dir::x);
            constexpr int j_offset = (dir0 == stencil::dir::y);
            constexpr int k_offset = (dir0 == stencil::dir::z);

            std::remove_cv_t<ArrayType> stencil = 0.0;
#pragma unroll
            for (int s = 1; s <= ngrow; ++s) {
                stencil += weights::first<ngrow>(s) *
                           (derivative_impl<1, {dir1}, ngrow, apply_grid_scaling, ArrayType>::eval(
                                i + s * i_offset, j + s * j_offset, k + s * k_offset, comp, arr, geom) -
                            derivative_impl<1, {dir1}, ngrow, apply_grid_scaling, ArrayType>::eval(
                                i - s * i_offset, j - s * j_offset, k - s * k_offset, comp, arr, geom));
            }
            if constexpr (apply_grid_scaling) {
                amrex::Real grid_fac =
                    amrex::Real(1.0) / (geom.CellSize(dir0)); // the first derivative calls handle the other factor
                return grid_fac * stencil;
            } else {
                return stencil;
            }
        }
    }
};

// --- THIRD DERIVATIVES ---
/**
 * @brief Implementation struct for compile-time unrolled third-order derivative stencils.
 * @tparam directions Compile-time array containing the three directions along which the derivatives are taken.
 * @tparam ngrow Amount of neighbour cells used in either direction away from the center.
 * @tparam apply_grid_scaling Whether to apply the inverse grid-spacing factors to the stencil result.
 * @tparam ArrayType Datatype of the array to evaluate the stencil on.
 *
 * The implementation of derivative stencils is deferred to this struct template because function templates do not
 * allow partial template specialisation.
 */
template <IndexArray<3> directions, int ngrow, bool apply_grid_scaling, typename ArrayType>
struct derivative_impl<3, directions, ngrow, apply_grid_scaling, ArrayType> {
    static constexpr int dir0 = directions[0]; ///< Explicitly extracted derivative direction.
    static constexpr int dir1 = directions[1]; ///< Explicitly extracted derivative direction.
    static constexpr int dir2 = directions[2]; ///< Explicitly extracted derivative direction.

    static_assert(dir0 >= 0 && dir0 <= 2);
    static_assert(dir1 >= 0 && dir1 <= 2);
    static_assert(dir2 >= 0 && dir2 <= 2);

    /**
     * @brief Compile-time unrolled third-order derivative evaluation function.
     * @param i Grid cell index in \f$x\f$-direction.
     * @param j Grid cell index in \f$y\f$-direction.
     * @param k Grid cell index in \f$z\f$-direction.
     * @param comp Component index in the MultiFab component range.
     * @param arr Reference to the array to evaluate the stencil on.
     * @param geom GPU-safe domain geometry data used to determine grid scaling factors.
     * @return Finite-difference stencil approximation of the third derivative of `arr[comp]` along `dir0, dir1, dir2`
     * at `(i, j, k)`.
     *
     * The implementation of derivative stencils is deferred to this struct template because function templates do not
     * allow partial template specialisation.
     */
    static AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::remove_cv_t<ArrayType>
    eval(int i, int j, int k, int comp, const amrex::Array4<ArrayType>& arr, const amrex::GeometryData& geom) {

        if constexpr (dir0 == dir1 && dir1 == dir2) { // unmixed derivative

            constexpr int i_offset = (dir0 == stencil::dir::x);
            constexpr int j_offset = (dir0 == stencil::dir::y);
            constexpr int k_offset = (dir0 == stencil::dir::z);

            std::remove_cv_t<ArrayType> stencil = 0.0;
#pragma unroll
            for (int s = 1; s <= ngrow; ++s) {
                stencil += weights::third<ngrow>(s) * (arr(i + s * i_offset, j + s * j_offset, k + s * k_offset, comp) -
                                                       arr(i - s * i_offset, j - s * j_offset, k - s * k_offset, comp));
            }
            if constexpr (apply_grid_scaling) {
                amrex::Real grid_fac =
                    amrex::Real(1.0) / (geom.CellSize(dir0) * geom.CellSize(dir1) * geom.CellSize(dir2));
                return grid_fac * stencil;
            } else {
                return stencil;
            }
        } else if constexpr (dir0 == dir1 || dir0 == dir2 ||
                             dir1 == dir2) { // derivative like xxy, two in the same direction
            constexpr std::pair<int, int> udirs = (dir0 == dir1)   ? std::pair<int, int>{dir2, dir0}
                                                  : (dir0 == dir2) ? std::pair<int, int>{dir1, dir0}
                                                                   : std::pair<int, int>{dir0, dir1};
            // udirs.first is the single derivative, udirs.second the double derivative

            constexpr int i_offset = (udirs.first == stencil::dir::x);
            constexpr int j_offset = (udirs.first == stencil::dir::y);
            constexpr int k_offset = (udirs.first == stencil::dir::z);
            // hence take a first derivative along udirs.first of derivative<ngrow,udirs.second,udirs.second>(...)
            std::remove_cv_t<ArrayType> stencil = 0.0;
#pragma unroll
            for (int s = 1; s <= ngrow; ++s) {
                stencil +=
                    weights::first<ngrow>(s) *
                    (derivative_impl<2, {udirs.second, udirs.second}, ngrow, apply_grid_scaling, ArrayType>::eval(
                         i + s * i_offset, j + s * j_offset, k + s * k_offset, comp, arr, geom) -
                     derivative_impl<2, {udirs.second, udirs.second}, ngrow, apply_grid_scaling, ArrayType>::eval(
                         i - s * i_offset, j - s * j_offset, k - s * k_offset, comp, arr, geom));
            }
            if constexpr (apply_grid_scaling) {
                amrex::Real grid_fac =
                    amrex::Real(1.0) /
                    (geom.CellSize(udirs.first)); // the second derivative call handles the other factors
                return grid_fac * stencil;
            } else {
                return stencil;
            }
        } else {
            constexpr int i_offset = (dir0 == stencil::dir::x);
            constexpr int j_offset = (dir0 == stencil::dir::y);
            constexpr int k_offset = (dir0 == stencil::dir::z);

            std::remove_cv_t<ArrayType> stencil = 0.0;
#pragma unroll
            for (int s = 1; s <= ngrow; ++s) {
                stencil += weights::first<ngrow>(s) *
                           (derivative_impl<2, {dir1, dir2}, ngrow, apply_grid_scaling, ArrayType>::eval(
                                i + s * i_offset, j + s * j_offset, k + s * k_offset, comp, arr, geom) -
                            derivative_impl<2, {dir1, dir2}, ngrow, apply_grid_scaling, ArrayType>::eval(
                                i - s * i_offset, j - s * j_offset, k - s * k_offset, comp, arr, geom));
            }
            if constexpr (apply_grid_scaling) {
                amrex::Real grid_fac =
                    amrex::Real(1.0) / (geom.CellSize(dir0)); // the second derivative call handles the other factors
                return grid_fac * stencil;
            } else {
                return stencil;
            }
        }
    }
};
} // namespace stencil_impl

} // namespace treesap