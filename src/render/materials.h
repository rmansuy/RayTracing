#pragma once

// How each kind of material sends light back along the ray that hit it.

#include <optional>

#include "core/math.h"
#include "core/ray.h"
#include "core/sampling.h"
#include "core/vec3.h"
#include "geometry/material.h"
#include "geometry/shapes.h"
#include "render/world.h"

// A ray to follow from a surface, and what becomes of the light it finds.
struct Branch {
    Ray ray;
    Path path;
    Color weight{1, 1, 1};     // share of that light sent back by the surface (per color)...
    double limit = kInfinity;  // ...once the light has been limited to this (see bounce_limit)
};

// What a surface sends back along the ray that hit it: the light known at once (lamps,
// sun, its own glow) and at most two rays to follow. Nothing here calls the tracer: it
// is the tracer that follows the branches, one after the other.
struct Scatter {
    Color light{0, 0, 0};
    int count = 0;
    Branch branches[2];

    void add(const std::optional<Branch>& branch) {
        if (branch) branches[count++] = *branch;
    }
    // The surface sends back only the share `k` of all this.
    Scatter& scale(const Color& k) {
        light = k * light;
        for (int i = 0; i < count; ++i) branches[i].weight = k * branches[i].weight;
        return *this;
    }
};

// One hit to shade: the ray, the surface, and how to start more rays from it.
struct Surface {
    const World& world;
    const Ray& ray;
    const Hit& hit;
    const Material& material;
    const Path& path;
    Rng& rng;
    Vec3 dir;          // unit direction of the ray
    double cos_theta;  // cosine of the angle between the ray and the normal
    Point3 above, below;  // the hit point, nudged out of and into the surface
    bool sharp;        // nothing matte between the camera and this ray

    // One more ray, if it can still change the pixel noticeably.
    std::optional<Branch> follow(const Point3& origin, const Vec3& direction, double share) const;
    // Mirror-like bounce. With a `roughness`, the surface is made of tiny tilted mirrors
    // (GGX microfacets): reflections blur, and stretch at grazing angles.
    std::optional<Branch> mirror(double roughness, double share) const;
};

// Light sent back along the ray, according to the material of the surface.
Scatter shade(const Surface& s);

// One function per kind of material (see Material::Type).
Scatter shade_diffuse(const Surface& s);
Scatter shade_paint(const Surface& s);
Scatter shade_metal(const Surface& s);
Scatter shade_thin_glass(const Surface& s);
Scatter shade_glass(const Surface& s);
