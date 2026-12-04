#pragma once

// Light arriving along a ray: surfaces, materials, lamps, sky and fog (path tracing).

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/color.h"
#include "core/math.h"
#include "core/sampling.h"
#include "render/guide.h"
#include "render/optics.h"
#include "render/world.h"
#include "scene/expr.h"
#include "geometry/material.h"

Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide = nullptr);
