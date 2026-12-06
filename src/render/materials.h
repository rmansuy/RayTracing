#pragma once

// How each kind of material sends light back along the ray that hit it.

#include "core/ray.h"
#include "core/sampling.h"
#include "core/vec3.h"
#include "geometry/shapes.h"
#include "render/world.h"

// One hit to shade: the ray, the surface, and how to follow more rays from it.
struct Surface {
    const World& world;
    const Ray& ray;
    const Hit& hit;
    const Path& path;
    Rng& rng;
    Vec3 dir;          // unit direction of the ray
    double cos_theta;  // cosine of the angle between the ray and the normal
    Point3 above, below;  // the hit point, nudged out of and into the surface
    bool sharp;        // nothing matte between the camera and this ray

    // Follows one more ray, if it can still change the pixel noticeably.
    Color follow(const Point3& origin, const Vec3& direction, double share) const;
    // Mirror-like bounce. With a `roughness`, the surface is made of tiny tilted mirrors
    // (GGX microfacets): reflections blur, and stretch at grazing angles.
    Color mirror(double roughness, double share) const;
};

// Light sent back along the ray, according to the material of the surface.
Color shade(const Surface& s);

// One function per kind of material (see Material::Type).
Color shade_diffuse(const Surface& s);
Color shade_paint(const Surface& s);
Color shade_metal(const Surface& s);
Color shade_thin_glass(const Surface& s);
Color shade_glass(const Surface& s);
