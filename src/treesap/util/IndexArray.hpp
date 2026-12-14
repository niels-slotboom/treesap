// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

/**
 * @file
 * @brief Implements the `treesap::IndexArray` helper class template.
 */

#pragma once

#include "AMReX.H"

#include <tuple>

namespace treesap {

/**
 * @brief Small helper struct template to contain tensor index arrays.
 * @note This struct template is needed because `amrex::GpuArray` does not allow `constexpr` usage of `operator[]`, and
 * `std::array` is not device-safe.
 */
template <int rank_> struct IndexArray {
    static_assert(rank_ >= 0);
    int data[rank_ > 0 ? rank_ : 1]{}; ///< Holds index data.

    /// `constexpr`-accessor
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int& operator[](int i) { return data[i]; }

    /// `constexpr`-accessor
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr const int& operator[](int i) const { return data[i]; }
};

// --- Structured Binding Interface ---
template <std::size_t I, int N> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int& get(IndexArray<N>& arr) {
    static_assert(I < N);
    return arr[I];
}

template <std::size_t I, int N>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr const int& get(const IndexArray<N>& arr) {
    static_assert(I < N);
    return arr[I];
}

template <std::size_t I, int N> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int&& get(IndexArray<N>&& arr) {
    static_assert(I < N);
    return static_cast<int&&>(arr[I]);
}

template <std::size_t I, int N>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr const int&& get(const IndexArray<N>&& arr) {
    static_assert(I < N);
    return static_cast<int&&>(arr[I]);
}

} // namespace treesap

// --- Structured Binding Interface ---
namespace std {
template <int N> struct tuple_size<treesap::IndexArray<N>> : integral_constant<size_t, N> {};
template <size_t I, int N> struct tuple_element<I, treesap::IndexArray<N>> {
    using type = int;
};
} // namespace std