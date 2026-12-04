#pragma once

#include "core/vec3.h"

struct Ray {
    Point3 origin;
    Vec3 direction;
    double time = 0;  // moment of the exposure: -0.5 (shutter opens) to +0.5 (shutter closes)

    Point3 at(double t) const { return origin + t * direction; }
};
