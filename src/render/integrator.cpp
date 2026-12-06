#include "render/integrator.h"

#include <algorithm>
#include <cmath>

#include "core/color.h"
#include "core/math.h"
#include "core/sampling.h"
#include "geometry/material.h"
#include "render/materials.h"

// Color seen along the ray, without the fog; `distance` receives the distance to what was hit.
static Color trace_clear(const World& world, const Ray& r, const Path& path, Rng& rng, double& distance, Guide* guide) {
    const Vec3 dir = unit_vector(r.direction);
    const bool sharp = path.bounces == 0;  // nothing matte between the camera and this ray

    auto hit = closest_hit(world, r);
    distance = hit ? hit->t * r.direction.length() : kInfinity;
    if (!hit) return sky_color(world, dir, sharp);

    const Material& m = *hit->material;
    if (guide && m.type != Material::Type::Light)
        *guide = {true, m.color_at(hit->local), hit->normal, hit->point, distance};
    const Vec3& n = hit->normal;
    const Surface surface{world, r, *hit, path, rng, dir, std::clamp(dot(-dir, n), 0.0, 1.0),
                          hit->point + world.settings.epsilon * n, hit->point - world.settings.epsilon * n, sharp};
    return shade(surface);
}

// Light scattered towards the ray's origin by the fog lying over its first `distance`
// meters. Lamps: one point per lamp, chosen near the lamp (equiangular sampling),
// which keeps the halos smooth. Sun: one point chosen evenly along the ray.
static Color fog_glow(const World& world, const Ray& r, const Vec3& dir, double distance, bool with_lights, Rng& rng) {
    const Fog& fog = world.fog;
    const double length = std::min(distance, fog.range);
    if (length <= 0) return {0, 0, 0};
    const double transmitted = std::exp(-fog.optical_depth(r.origin, dir, length));
    Color glow = (1 - transmitted) * fog.color * fog.ambient;
    if (!with_lights) return glow;

    for (const Lamp& lamp : world.lamps) {
        const Point3 center = lamp.position + r.time * lamp.shift;
        const double along = dot(center - r.origin, dir);
        const double away = std::max((r.origin + along * dir - center).length(), lamp.radius);
        const double a0 = std::atan2(-along, away), a1 = std::atan2(length - along, away);
        if (a1 - a0 < 1e-9) continue;
        const double t = along + away * std::tan(a0 + (a1 - a0) * random_double(rng));
        const Point3 p = r.origin + t * dir;
        const Vec3 to_lamp = center - p;
        const double d = to_lamp.length();
        if (d < 1e-6) continue;
        const Vec3 towards = to_lamp / d;
        double share = lamp.beam(-towards);
        if (share <= 0) continue;
        // light at p / pdf of p: the 1/d^2 of the lamp cancels against the sampling.
        share *= fog.density_at(p.y) * fog.phase(dot(-towards, dir)) * (a1 - a0) / away *
                 std::exp(-fog.optical_depth(r.origin, dir, t) - fog.optical_depth(p, towards, d));
        if (share * brightest(lamp.power) < 1e-5) continue;
        glow += (share * fog.color * lamp.power) * visibility(world, p, towards, r.time, d - lamp.radius);
    }

    if (brightest(world.sun.light) > 0) {
        const double t = length * random_double(rng);
        const Point3 p = r.origin + t * dir;
        const double share = fog.density_at(p.y) * fog.phase(dot(world.sun.direction, dir)) * length *
                             std::exp(-fog.optical_depth(r.origin, dir, t) - fog.optical_depth(p, world.sun.direction, kInfinity));
        if (share > 1e-6) glow += (share * fog.color * world.sun.light) * visibility(world, p, world.sun.direction, r.time);
    }
    return glow;
}

Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide) {
    double distance;
    const Color seen = trace_clear(world, r, path, rng, distance, guide);
    if (!world.fog.on) return seen;
    const Vec3 dir = unit_vector(r.direction);
    const double through = std::exp(-world.fog.optical_depth(r.origin, dir, distance));
    return through * seen + fog_glow(world, r, dir, distance, path.bounces == 0, rng);
}
