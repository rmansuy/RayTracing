#pragma once

// The objects of a scene, as plain tables: the materials, and the parts, each one a mesh
// with the way it moves. Nothing here points to anything else: a part names its
// materials by their number, which makes the whole easy to hand to another kind of
// processor.

#include <optional>
#include <vector>

#include "core/ray.h"
#include "geometry/material.h"
#include "geometry/mesh.h"
#include "geometry/shapes.h"

// Objects that stand still or move together during the exposure.
struct Part {
    Mesh mesh;
    Motion motion;
    bool moving = false;  // false: `motion` is not used
    bool shadow = true;   // false: the light goes past these objects (shadow = no)
};

struct Scene {
    std::vector<Material> materials;
    std::vector<Part> parts;
};

// Closest hit of the ray, from t_min on. Moving objects are met where they are at the
// ray's time.
std::optional<Hit> closest_hit(const Scene& scene, const Ray& r, double t_min);

// Share of the light (per color) that gets through along the ray between t_min and
// t_max: black if something opaque is in the way, tinted by the glass that is crossed.
Color transmittance(const Scene& scene, const Ray& r, double t_min, double t_max);
