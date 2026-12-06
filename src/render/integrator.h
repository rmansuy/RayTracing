#pragma once

// Light arriving along a ray: surfaces, materials, lamps, sky and fog (path tracing).

#include "core/sampling.h"
#include "render/guide.h"
#include "render/world.h"

Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide = nullptr);
