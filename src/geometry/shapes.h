#pragma once

#include <cmath>
#include <optional>
#include <vector>

#include "core/ray.h"
#include "geometry/material.h"

struct Hit {
    double t;
    Point3 point;
    Vec3 normal;      // unit shading normal, always facing against the incoming ray
    bool front_face;  // true if the ray hit the outside of the surface
    int material;     // its number in the table of materials of the scene
    Point3 local;     // the same point on the object at rest (differs from `point` on moving objects)
};

// How an object moves while the picture is taken (motion blur): it slides by `shift`
// and turns by `angle` radians around the line through `center` along `axis`.
// At the time 0 (middle of the exposure) the object is where the scene file puts it.
struct Motion {
    Vec3 shift{0, 0, 0};
    double angle = 0;
    Vec3 axis{0, 0, 1};  // unit vector
    Point3 center{0, 0, 0};

    static Vec3 turned(const Vec3& v, const Vec3& axis, double angle) {
        const double c = std::cos(angle), s = std::sin(angle);
        return c * v + s * cross(axis, v) + ((1 - c) * dot(axis, v)) * axis;
    }
    // World (at the given time) -> object at rest, and back for directions.
    Vec3 direction_to_rest(const Vec3& v, double time) const {
        return angle == 0 ? v : turned(v, axis, -angle * time);
    }
    Vec3 direction_to_world(const Vec3& v, double time) const {
        return angle == 0 ? v : turned(v, axis, angle * time);
    }
    Point3 to_rest(const Point3& p, double time) const {
        const Point3 q = p - time * shift;
        return angle == 0 ? q : center + turned(q - center, axis, -angle * time);
    }
};
