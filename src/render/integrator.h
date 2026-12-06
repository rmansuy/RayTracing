#pragma once

// Light arriving along a ray: surfaces, materials, lamps, sky and fog (path tracing).

#include "core/sampling.h"
#include "render/guide.h"
#include "render/materials.h"
#include "render/world.h"

Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide = nullptr);

// What one ray brings by itself, before the rays that start from what it hit.
struct Step {
    Scatter surface;       // light of what was hit (or of the sky), and the rays to follow
    double through = 1;    // share of all that light left by the fog on the way back
    Color glow{0, 0, 0};   // light scattered towards the ray's origin by the fog
};

// Light brought by the ray once the rays of `surface` have brought theirs: each one
// adds `weight * limited(its light, limit)` to `surface.light`, in order; then the fog
// applies: `through * light + glow`. `trace` does exactly this, without calling itself.
Step trace_step(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide = nullptr);
