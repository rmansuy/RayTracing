#pragma once

// The path tracer of the engine (render/integrator, render/materials), rewritten on the
// tables and in single precision, exactly as the shaders of the graphics processor do
// it: same steps, same random numbers. It is what the shaders are checked against, and
// is itself checked against the engine by the unit tests.

#include "core/sampling.h"
#include "gpu/tables.h"

namespace gpu {

// Light coming back along the ray: surfaces lit by the sun and the lamps, reflections,
// glass, sky, bounces between matte surfaces, fog. `rng` must be the one camera_ray left.
Light trace(const Tables& tables, const Ray& ray, Rng& rng);

}  // namespace gpu
