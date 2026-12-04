#pragma once

#include "core/vec3.h"

// What a camera ray first meets: guides the removal of the grain (see `denoise`).
struct Guide {
    bool surface = false;  // false: sky or a light, which are left untouched
    Color albedo{0, 0, 0};
    Vec3 normal{0, 0, 0};
    Point3 position{0, 0, 0};
    double depth = 0;
};
