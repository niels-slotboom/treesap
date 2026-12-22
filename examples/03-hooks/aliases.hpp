// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Niels Slotboom

#pragma once

// TreESaP includes
#include "tensor/RankNAlias.hpp"

namespace sim {
using UAliasType = treesap::tensor::VectorAlias<>;                 // alias for the u variable
using VAliasType = treesap::tensor::VectorAlias<UAliasType::next>; // alias for the v variable
inline constexpr int ncomp = VAliasType::next;
} // namespace sim