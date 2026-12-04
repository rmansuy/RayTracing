#pragma once

// Fog of the [fog] section: attenuation along the rays and light scattered by the fog.

#include <cmath>

#include "core/math.h"
#include "core/vec3.h"
#include "scene/config.h"

// Fog ([fog] section): light is dimmed along every ray, and the fog itself glows with the
// light it scatters (halos and beams of the lamps, glow of the sky).
struct Fog {
    bool on = false;
    double density = 0;    // share of the light stopped per meter, at the height `base`
    double height = 0;     // the fog thins by e^-1 every `height` meters upwards (0 = same everywhere)
    double base = 0;
    Color color{1, 1, 1};  // share of the stopped light that is scattered (the rest is absorbed)
    double anisotropy = 0; // -1..1: how much the light keeps going forward when scattered (0 = every way)
    double range = 1000;   // fog only up to this distance from the start of each ray
    Color ambient{0, 0, 0};// light coming from everywhere (sky) that the fog scatters

    double density_at(double y) const { return height > 0 ? density * std::exp(-(y - base) / height) : density; }

    // Integral of the density along the ray from `o`, unit direction `d`, over `distance` meters.
    double optical_depth(const Point3& o, const Vec3& d, double distance) const {
        distance = std::min(distance, range);
        if (height <= 0) return density * distance;
        const double k = d.y / height;
        const double start = density_at(o.y);
        if (std::abs(k * distance) < 1e-6) return start * distance;
        return start * (1 - std::exp(-k * distance)) / k;
    }
    // Share of the light that gets through `distance` meters of fog.
    double transmittance(const Point3& o, const Vec3& d, double distance) const {
        return on ? std::exp(-optical_depth(o, d, distance)) : 1.0;
    }
    // Henyey-Greenstein phase function: share of the light scattered by an angle whose cosine is c.
    double phase(double c) const {
        const double g = anisotropy, denom = 1 + g * g - 2 * g * c;
        return (1 - g * g) / (4 * kPi * denom * std::sqrt(denom));
    }
};


// Reads the optional [fog] section. `fill` is the average light of the sky, which lights
// the fog unless the section gives its own "ambient" light.
Fog load_fog(const Config& config, const Color& fill);
