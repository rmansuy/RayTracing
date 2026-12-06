#include "render/integrator.h"

#include <algorithm>
#include <cmath>

#include "core/color.h"
#include "core/math.h"
#include "core/sampling.h"
#include "geometry/material.h"
#include "render/materials.h"

// What the ray hits, without the fog; `distance` receives the distance to it.
static Scatter trace_clear(const World& world, const Ray& r, const Path& path, Rng& rng, double& distance, Guide* guide) {
    const Vec3 dir = unit_vector(r.direction);
    const bool sharp = path.bounces == 0;  // nothing matte between the camera and this ray

    auto hit = closest_hit(world, r);
    distance = hit ? hit->t * r.direction.length() : kInfinity;
    if (!hit) {
        Scatter sky;
        sky.light = sky_color(world, dir, sharp);
        return sky;
    }

    const Material& m = world.objects.materials[hit->material];
    if (guide && m.type != Material::Type::Light)
        *guide = {true, m.color_at(hit->local, *world.objects.materials.tables), hit->normal, hit->point, distance};
    const Vec3& n = hit->normal;
    const Surface surface{world, r, *hit, m, path, rng, dir, std::clamp(dot(-dir, n), 0.0, 1.0),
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

Step trace_step(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide) {
    Step step;
    double distance;
    step.surface = trace_clear(world, r, path, rng, distance, guide);
    if (world.fog.on) {
        const Vec3 dir = unit_vector(r.direction);
        step.through = std::exp(-world.fog.optical_depth(r.origin, dir, distance));
        step.glow = fog_glow(world, r, dir, distance, path.bounces == 0, rng);
    }
    return step;
}

// The rays form a tree: the camera ray, the rays that start where it hit, and so on.
// The tree is walked without any function calling itself: the rays still to trace wait
// in `waiting`, and `open` holds the rays already traced whose branches are not all
// back yet, from the camera ray down to the one being completed.
Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide) {
    struct Waiting {
        Ray ray;
        Path path;
        Color weight;
        double limit;
    };
    struct Open {
        Color light;   // its own light, plus what its branches have brought so far
        double through;
        Color glow;
        Color weight;  // what its parent does with its light (see Branch)
        double limit;
        int missing;   // branches not back yet
    };
    // A ray leaves at most one other ray waiting at each depth.
    Waiting waiting[kMaxTraceDepth + 2];
    Open open[kMaxTraceDepth + 1];
    int waiting_count = 0, open_count = 0;
    waiting[waiting_count++] = {r, path, {1, 1, 1}, kInfinity};

    for (;;) {
        const Waiting next = waiting[--waiting_count];
        const Step step = trace_step(world, next.ray, next.path, rng, open_count == 0 ? guide : nullptr);
        open[open_count++] = {step.surface.light, step.through, step.glow, next.weight, next.limit, step.surface.count};
        // Last branch on top: the first one is traced first, with everything that follows from it.
        for (int i = step.surface.count - 1; i >= 0; --i) {
            const Branch& b = step.surface.branches[i];
            waiting[waiting_count++] = {b.ray, b.path, b.weight, b.limit};
        }
        // Rays with nothing left to wait for hand their light to their parent.
        while (open[open_count - 1].missing == 0) {
            const Open done = open[--open_count];
            const Color light = done.through * done.light + done.glow;
            if (open_count == 0) return light;
            Open& parent = open[open_count - 1];
            parent.light += done.weight * limited(light, done.limit);
            --parent.missing;
        }
    }
}
