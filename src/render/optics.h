#pragma once

// Reflection and refraction of a ray on a surface.

#include <cmath>

#include "core/vec3.h"

inline Vec3 reflect(const Vec3& v, const Vec3& n) { return v - 2 * dot(v, n) * n; }

inline Vec3 refract(const Vec3& uv, const Vec3& n, double eta_ratio) {
    const double cos_theta = std::min(dot(-uv, n), 1.0);
    const Vec3 perp = eta_ratio * (uv + cos_theta * n);
    const Vec3 parallel = -std::sqrt(std::fabs(1.0 - perp.length_squared())) * n;
    return perp + parallel;
}

// Schlick's approximation: share of light reflected by glass at a given angle.
inline double reflectance(double cosine, double eta_ratio) {
    double r0 = (1 - eta_ratio) / (1 + eta_ratio);
    r0 = r0 * r0;
    return r0 + (1 - r0) * std::pow(1 - cosine, 5);
}
