#pragma once

// The path tracer of the engine (render/integrator, render/materials), rewritten on the
// tables and in single precision, exactly as the shaders of the graphics processor do
// it: same steps, same random numbers. It is what the shaders are checked against, and
// is itself checked against the engine by the unit tests.

#include "core/sampling.h"
#include "gpu/tables.h"
#include "render/renderer.h"

namespace gpu {

// Light coming back along the ray: surfaces lit by the sun and the lamps, reflections,
// glass, sky, bounces between matte surfaces, fog. `rng` must be the one camera_ray left.
// `seen`, when given, receives what the ray first meets.
Light trace(const Tables& tables, const Ray& ray, Rng& rng, Seen* seen = nullptr);

// One more sample of a pixel (samples whose light is not a number are left out).
void add_sample(Sums& sums, const Light& light, const Seen& seen);

// The picture and its guides from the sums of `samples` samples per pixel, as
// render_image gives them.
RenderResult to_picture(const std::vector<Sums>& sums, int width, int height, int samples);

}  // namespace gpu
