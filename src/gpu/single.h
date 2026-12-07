#pragma once

// Vectors in single precision, as the graphics processor computes: what the walks of the
// tables and the tracer that follows the shaders share.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/sampling.h"
#include "core/vec3.h"

namespace gpu {

// Material::Type, as the tables hold it.
inline constexpr std::uint32_t kDiffuse = 0, kMetal = 1, kGlass = 2, kThinGlass = 3, kPaint = 4, kLight = 5;

struct F3 {
    float x = 0, y = 0, z = 0;
    F3() = default;
    F3(float x, float y, float z) : x(x), y(y), z(z) {}
    explicit F3(const float* p) : x(p[0]), y(p[1]), z(p[2]) {}
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
inline F3 operator+(const F3& a, const F3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline F3 operator-(const F3& a, const F3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline F3 operator-(const F3& a) { return {-a.x, -a.y, -a.z}; }
inline F3 operator*(float k, const F3& a) { return {k * a.x, k * a.y, k * a.z}; }
inline F3 operator*(const F3& a, const F3& b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline float dot(const F3& a, const F3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline F3 cross(const F3& a, const F3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline F3 unit(const F3& v) { return (1 / std::sqrt(dot(v, v))) * v; }
inline float brightest(const F3& c) { return std::max({c.x, c.y, c.z}); }

inline void store(float* to, const Vec3& v) {
    to[0] = static_cast<float>(v.x);
    to[1] = static_cast<float>(v.y);
    to[2] = static_cast<float>(v.z);
}
inline void store(float* to, const F3& v) {
    to[0] = v.x;
    to[1] = v.y;
    to[2] = v.z;
}

// A random number in [0, 1) that single precision holds exactly.
inline float random_float(Rng& rng) { return static_cast<float>(rng() >> 8) * (1.0f / 16777216.0f); }

// v turned by `angle` radians around the unit vector `axis`.
inline F3 turned(const F3& v, const F3& axis, float angle) {
    const float c = std::cos(angle), s = std::sin(angle);
    return c * v + s * cross(axis, v) + ((1 - c) * dot(axis, v)) * axis;
}

}  // namespace gpu
