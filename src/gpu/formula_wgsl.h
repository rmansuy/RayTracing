#pragma once

// The formulas of a scene written in the shading language of the graphics processor
// (WGSL): each one becomes a plain function, so that nothing has to be run one
// instruction at a time there.

#include <string>

#include "gpu/tables.h"

namespace gpu {

// For every formula of the tables a function formula_<n>(p), and the function
// formula(program, p) that picks one by its number. They give the values of the formula
// at the point p: up to three (the color of the sky).
// Throws std::runtime_error on a formula that is not well formed.
std::string formulas_to_wgsl(const Tables& tables);

}  // namespace gpu
