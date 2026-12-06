#pragma once

// A picture held in memory, read like endless tiles (photo textures).

#include <vector>

#include "core/vec3.h"

struct Picture {
    int width = 0, height = 0;
    std::vector<float> rgb;  // width * height * 3 values in 0..1, row by row from the top

    // Color at the point (u, v) of the endlessly repeated picture: one tile per unit, u to
    // the right and v downwards, smoothed between neighbouring pixels.
    Color at(double u, double v) const;
};
