#include "render/materials.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/color.h"
#include "core/math.h"
#include "geometry/material.h"
#include "render/integrator.h"
#include "render/optics.h"
#include "scene/expr.h"

Color Surface::follow(const Point3& origin, const Vec3& direction, double share) const {
    if (path.depth + 1 >= world.settings.max_depth || path.weight * share < world.settings.min_contribution) return {0, 0, 0};
    return trace(world, Ray{origin, direction, ray.time}, Path{path.depth + 1, path.bounces, path.weight * share}, rng);
}

Color Surface::mirror(double fuzz, double share) const {
    const Vec3& n = hit.normal;
    Vec3 reflected = reflect(dir, n);
    if (fuzz > 0) reflected += fuzz * random_in_unit_sphere(rng);
    if (dot(reflected, n) <= 0) return {0, 0, 0};  // went below the surface
    const Color c = follow(above, reflected, share);
    // A blurred reflection cannot show the sun as a sharp point: without this limit,
    // the few rays that happen to find it would leave isolated white dots.
    return fuzz > 0 ? limited(c, world.settings.bounce_limit) : c;
}

// Direction of the metal flake found at point p (one flake per small cube of space).
namespace {

Vec3 flake_normal(const Material& m, const Point3& p, const Vec3& n) {
    const auto ix = static_cast<std::int32_t>(std::floor(p.x / m.flake_size));
    const auto iy = static_cast<std::int32_t>(std::floor(p.y / m.flake_size));
    const auto iz = static_cast<std::int32_t>(std::floor(p.z / m.flake_size));
    auto random = [&](std::int32_t salt) {
        return expr::lattice_hash(ix + salt, iy - salt, iz ^ salt) * (2.0 / 4294967295.0) - 1.0;
    };
    return unit_vector(n + m.flake_spread * Vec3{random(101), random(2003), random(30011)});
}

}  // namespace

// Light sent back by a matte surface: sun (with soft shadows), plus the light of the sky
// and of the surrounding objects, found by following one random ray.
Color shade_diffuse(const Surface& s) {
    const World& world = s.world;
    const Hit& hit = s.hit;
    const Material& m = *hit.material;
    const Vec3& dir = s.dir;
    const double time = s.ray.time;
    const Path& path = s.path;
    Rng& rng = s.rng;

    const Color albedo = m.color_at(hit.local);
    const Vec3& n = hit.normal;
    const Point3& origin = s.above;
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

    const double facing_sun = dot(n, world.sun.direction);
    if (facing_sun > 0 && brightest(world.sun.light) > 0) {
        double dx, dy;
        random_in_unit_disc(rng, dx, dy);  // aim at a random point of the sun's disc
        const Vec3 towards_sun =
            unit_vector(world.sun.direction + world.sun.radius * (dx * world.sun.u + dy * world.sun.v));
        const Color sun = (world.sun.light * world.fog.transmittance(origin, towards_sun, kInfinity)) *
                          visibility(world, origin, towards_sun, time);
        if (brightest(sun) > 0) receive(world.sun.direction, facing_sun, sun);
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
    if (path.bounces < world.settings.bounces && path.depth + 1 < world.settings.max_depth && weight >= world.settings.min_contribution) {
        const Color in = trace(world, Ray{origin, random_matte_direction(n, rng), time},
                               Path{path.depth + 1, path.bounces + 1, weight}, rng);
        light += limited(in, world.settings.bounce_limit);
    } else {
        light += world.fill;
    }
    return albedo * light + highlight;
}

// Colored base under a varnish: reflects a little face-on, much more at grazing angles.
Color shade_paint(const Surface& s) {
    const Material& m = *s.hit.material;
    const double kr = m.shine + m.fresnel * (1.0 - m.shine) * std::pow(1.0 - s.cos_theta, 5);
    Color c = (1.0 - kr) * shade_diffuse(s);
    if (s.sharp) c += kr * s.mirror(m.fuzz, kr);
    return c;
}

// Mirror tinted by the color, optionally blurred.
Color shade_metal(const Surface& s) {
    const Material& m = *s.hit.material;
    const Color tint = m.color_at(s.hit.local);
    return tint * s.mirror(m.fuzz, brightest(tint));
}

// Window pane: the ray continues straight on, tinted, plus a reflection.
Color shade_thin_glass(const Surface& s) {
    const Material& m = *s.hit.material;
    const double kr = reflectance(s.cos_theta, 1.0 / m.ior);
    Color c = (1.0 - kr) * m.albedo * s.follow(s.below, s.dir, (1.0 - kr) * brightest(m.albedo));
    if (s.sharp) c += kr * s.mirror(0.0, kr);
    return c;
}

// Solid glass: the ray bends as it goes in or out, plus a reflection.
Color shade_glass(const Surface& s) {
    const Material& m = *s.hit.material;
    const double eta_ratio = s.hit.front_face ? 1.0 / m.ior : m.ior;
    const double sin_theta = std::sqrt(1.0 - s.cos_theta * s.cos_theta);
    const double tint = brightest(m.albedo);
    if (eta_ratio * sin_theta > 1.0) return m.albedo * s.mirror(0.0, tint);  // total internal reflection

    // Blend reflection and refraction by their physical weights (no sampling noise).
    const double kr = reflectance(s.cos_theta, eta_ratio);
    Color c = (1.0 - kr) * s.follow(s.below, refract(s.dir, s.hit.normal, eta_ratio), (1.0 - kr) * tint);
    if (s.sharp) c += kr * s.mirror(0.0, kr * tint);
    return m.albedo * c;
}

Color shade(const Surface& s) {
    const Material& m = *s.hit.material;
    switch (m.type) {
        case Material::Type::Light: return m.albedo;
        case Material::Type::Diffuse: return shade_diffuse(s);
        case Material::Type::Paint: return shade_paint(s);
        case Material::Type::Metal: return shade_metal(s);
        case Material::Type::ThinGlass: return shade_thin_glass(s);
        case Material::Type::Glass: return shade_glass(s);
    }
    return {0, 0, 0};
}
