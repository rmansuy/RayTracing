#pragma once

// Random numbers and random directions used by the Monte Carlo rendering.

#include <cmath>
#include <cstdint>

#include "core/math.h"
#include "core/vec3.h"

// Small random number generator (PCG32, by M. O'Neill: www.pcg-random.org). Its whole
// state is two numbers, so every sample of every pixel can have its own: samples can
// then be computed in any order, on any processor, and give the same picture.
struct Rng {
    using result_type = std::uint32_t;

    // `stream` picks one of many unrelated sequences, `seed` where to start in it.
    explicit Rng(std::uint64_t seed, std::uint64_t stream = 0) : step_((stream << 1) | 1) {
        (*this)();
        state_ += seed;
        (*this)();
    }

    // Next number, from 0 to 2^32 - 1.
    std::uint32_t operator()() {
        const std::uint64_t old = state_;
        state_ = old * 6364136223846793005ULL + step_;
        const auto mixed = static_cast<std::uint32_t>(((old >> 18) ^ old) >> 27);
        const auto turn = static_cast<std::uint32_t>(old >> 59);
        return (mixed >> turn) | (mixed << ((32 - turn) & 31));
    }

    bool operator==(const Rng&) const = default;

private:
    std::uint64_t state_ = 0, step_;
};

inline double random_double(Rng& rng) { return rng() * (1.0 / 4294967296.0); }  // in [0, 1)

inline Vec3 random_in_unit_sphere(Rng& rng) {
    while (true) {
        const Vec3 p{2 * random_double(rng) - 1, 2 * random_double(rng) - 1,
                     2 * random_double(rng) - 1};
        if (p.length_squared() < 1) return p;
    }
}

inline void random_in_unit_disc(Rng& rng, double& x, double& y) {
    do {
        x = 2 * random_double(rng) - 1;
        y = 2 * random_double(rng) - 1;
    } while (x * x + y * y >= 1);
}

// Two unit vectors perpendicular to n and to each other.
inline void make_basis(const Vec3& n, Vec3& a, Vec3& b) {
    a = unit_vector(cross(std::fabs(n.x) > 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0}, n));
    b = cross(n, a);
}

// Random direction above a surface, more often close to its normal n: this is how
// a matte surface receives its light.
inline Vec3 random_matte_direction(const Vec3& n, Rng& rng) {
    Vec3 a, b;
    make_basis(n, a, b);
    const double r = std::sqrt(random_double(rng)), angle = 2 * kPi * random_double(rng);
    return r * std::cos(angle) * a + r * std::sin(angle) * b + std::sqrt(std::max(0.0, 1 - r * r)) * n;
}
