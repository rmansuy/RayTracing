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

inline Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide = nullptr);

// Direction of the metal flake found at point p (one flake per small cube of space).
inline Vec3 flake_normal(const Material& m, const Point3& p, const Vec3& n) {
    const auto ix = static_cast<std::int32_t>(std::floor(p.x / m.flake_size));
    const auto iy = static_cast<std::int32_t>(std::floor(p.y / m.flake_size));
    const auto iz = static_cast<std::int32_t>(std::floor(p.z / m.flake_size));
    auto random = [&](std::int32_t salt) {
        return expr::lattice_hash(ix + salt, iy - salt, iz ^ salt) * (2.0 / 4294967295.0) - 1.0;
    };
    return unit_vector(n + m.flake_spread * Vec3{random(101), random(2003), random(30011)});
}

// Light sent back by a matte surface: sun (with soft shadows), plus the light of the sky
// and of the surrounding objects, found by following one random ray.
inline Color shade_matte(const World& world, const Hit& hit, const Material& m, const Vec3& dir, double time,
                  const Path& path, Rng& rng) {
    const Color albedo = m.color_at(hit.local);
    const Vec3& n = hit.normal;
    const Point3 origin = hit.point + world.epsilon * n;
    Color light{0, 0, 0}, highlight{0, 0, 0};

    // Light `in` arriving from the direction `towards` (unit vector), already shadowed.
    auto receive = [&](const Vec3& towards, double facing, const Color& in) {
        light += facing * in;
        const Vec3 halfway = unit_vector(towards - dir);
        if (m.specular > 0)
            highlight += (m.specular * std::pow(std::max(0.0, dot(n, halfway)), m.specular_power)) * in;
        if (m.flakes > 0) {
            const double aligned = std::max(0.0, dot(flake_normal(m, hit.local, n), halfway));
            highlight += (m.flakes * std::pow(aligned, m.flake_power)) * m.flake_color * in;
        }
    };

    const double facing_sun = dot(n, world.sun_dir);
    if (facing_sun > 0 && brightest(world.sun_light) > 0) {
        double dx, dy;
        random_in_unit_disc(rng, dx, dy);  // aim at a random point of the sun's disc
        const Vec3 towards_sun =
            unit_vector(world.sun_dir + world.sun_radius * (dx * world.sun_u + dy * world.sun_v));
        const Color sun = (world.sun_light * world.fog.transmittance(origin, towards_sun, kInfinity)) *
                          visibility(world, origin, towards_sun, time);
        if (brightest(sun) > 0) receive(world.sun_dir, facing_sun, sun);
    }

    for (const Lamp& lamp : world.lamps) {
        const Point3 target = lamp.position + time * lamp.shift + lamp.radius * random_in_unit_sphere(rng);
        const Vec3 to_lamp = target - origin;
        const double distance = to_lamp.length();
        if (distance < 1e-6) continue;
        const Vec3 towards = to_lamp / distance;
        const double facing = dot(n, towards);
        if (facing <= 0) continue;
        double share = lamp.beam(-towards) / std::max(distance * distance, lamp.radius * lamp.radius);
        if (share <= 0) continue;
        // Lamps too far or too weak to matter here are not tested for shadows.
        if (facing * share * brightest(lamp.power) * brightest(albedo) < 1e-4) continue;
        share *= world.fog.transmittance(origin, towards, distance);
        const Color in = (share * lamp.power) * visibility(world, origin, towards, time, distance - lamp.radius);
        if (brightest(in) > 0) receive(towards, facing, in);
    }

    const double weight = path.weight * brightest(albedo);
    if (path.bounces < world.bounces && path.depth + 1 < world.max_depth && weight >= world.min_contribution) {
        const Color in = trace(world, Ray{origin, random_matte_direction(n, rng), time},
                               Path{path.depth + 1, path.bounces + 1, weight}, rng);
        light += limited(in, world.bounce_limit);
    } else {
        light += world.fill;
    }
    return albedo * light + highlight;
}

// Color seen along the ray, without the fog; `distance` receives the distance to what was hit.
inline Color trace_clear(const World& world, const Ray& r, const Path& path, Rng& rng, double& distance, Guide* guide) {
    const Vec3 dir = unit_vector(r.direction);
    const bool sharp = path.bounces == 0;  // nothing matte between the camera and this ray

    auto hit = closest_hit(world, r);
    distance = hit ? hit->t * r.direction.length() : kInfinity;
    if (!hit) return sky_color(world, dir, sharp);

    const Material& m = *hit->material;
    if (guide && m.type != Material::Type::Light)
        *guide = {true, m.color_at(hit->local), hit->normal, hit->point, distance};
    const Vec3& n = hit->normal;
    const double cos_theta = std::clamp(dot(-dir, n), 0.0, 1.0);
    const Point3 above = hit->point + world.epsilon * n, below = hit->point - world.epsilon * n;

    // Follows one more ray, if it can still change the pixel noticeably.
    auto follow = [&](const Point3& origin, const Vec3& direction, double share) -> Color {
        if (path.depth + 1 >= world.max_depth || path.weight * share < world.min_contribution) return {0, 0, 0};
        return trace(world, Ray{origin, direction, r.time}, Path{path.depth + 1, path.bounces, path.weight * share}, rng);
    };
    // Mirror-like bounce, optionally blurred by `fuzz`.
    auto mirror = [&](double fuzz, double share) -> Color {
        Vec3 reflected = reflect(dir, n);
        if (fuzz > 0) reflected += fuzz * random_in_unit_sphere(rng);
        if (dot(reflected, n) <= 0) return {0, 0, 0};  // went below the surface
        const Color c = follow(above, reflected, share);
        // A blurred reflection cannot show the sun as a sharp point: without this limit,
        // the few rays that happen to find it would leave isolated white dots.
        return fuzz > 0 ? limited(c, world.bounce_limit) : c;
    };

    switch (m.type) {
        case Material::Type::Light:
            return m.albedo;
        case Material::Type::Diffuse:
            return shade_matte(world, *hit, m, dir, r.time, path, rng);
        case Material::Type::Paint: {
            // Varnish: reflects a little face-on, much more at grazing angles.
            const double kr = m.shine + m.fresnel * (1.0 - m.shine) * std::pow(1.0 - cos_theta, 5);
            Color c = (1.0 - kr) * shade_matte(world, *hit, m, dir, r.time, path, rng);
            if (sharp) c += kr * mirror(m.fuzz, kr);
            return c;
        }
        case Material::Type::Metal: {
            const Color tint = m.color_at(hit->local);
            return tint * mirror(m.fuzz, brightest(tint));
        }
        case Material::Type::ThinGlass: {
            // Window pane: the ray continues straight on, tinted, plus a reflection.
            const double kr = reflectance(cos_theta, 1.0 / m.ior);
            Color c = (1.0 - kr) * m.albedo * follow(below, dir, (1.0 - kr) * brightest(m.albedo));
            if (sharp) c += kr * mirror(0.0, kr);
            return c;
        }
        case Material::Type::Glass: {
            const double eta_ratio = hit->front_face ? 1.0 / m.ior : m.ior;
            const double sin_theta = std::sqrt(1.0 - cos_theta * cos_theta);
            const double tint = brightest(m.albedo);
            if (eta_ratio * sin_theta > 1.0) return m.albedo * mirror(0.0, tint);  // total internal reflection

            // Blend reflection and refraction by their physical weights (no sampling noise).
            const double kr = reflectance(cos_theta, eta_ratio);
            Color c = (1.0 - kr) * follow(below, refract(dir, n, eta_ratio), (1.0 - kr) * tint);
            if (sharp) c += kr * mirror(0.0, kr * tint);
            return m.albedo * c;
        }
    }
    return {0, 0, 0};
}

// Light scattered towards the ray's origin by the fog lying over its first `distance`
// meters. Lamps: one point per lamp, chosen near the lamp (equiangular sampling),
// which keeps the halos smooth. Sun: one point chosen evenly along the ray.
inline Color fog_glow(const World& world, const Ray& r, const Vec3& dir, double distance, bool with_lights, Rng& rng) {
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

    if (brightest(world.sun_light) > 0) {
        const double t = length * random_double(rng);
        const Point3 p = r.origin + t * dir;
        const double share = fog.density_at(p.y) * fog.phase(dot(world.sun_dir, dir)) * length *
                             std::exp(-fog.optical_depth(r.origin, dir, t) - fog.optical_depth(p, world.sun_dir, kInfinity));
        if (share > 1e-6) glow += (share * fog.color * world.sun_light) * visibility(world, p, world.sun_dir, r.time);
    }
    return glow;
}

inline Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide) {
    double distance;
    const Color seen = trace_clear(world, r, path, rng, distance, guide);
    if (!world.fog.on) return seen;
    const Vec3 dir = unit_vector(r.direction);
    const double through = std::exp(-world.fog.optical_depth(r.origin, dir, distance));
    return through * seen + fog_glow(world, r, dir, distance, path.bounces == 0, rng);
}
