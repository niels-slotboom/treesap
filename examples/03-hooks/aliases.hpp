#pragma once

#include "tensor/RankNAlias.hpp"

namespace sim {
using UAliasType = treesap::tensor::VectorAlias<>;                 // alias for the u variable
using VAliasType = treesap::tensor::VectorAlias<UAliasType::next>; // alias for the v variable
inline constexpr int ncomp = VAliasType::next;
} // namespace sim