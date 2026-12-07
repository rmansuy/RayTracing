#include "render/materials.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/color.h"
#include "core/math.h"
#include "geometry/material.h"
#include "render/optics.h"
#include "scene/expr.h"

std::optional<Branch> Surface::follow(const Point3& origin, const Vec3& direction, double share) const {
    if (path.depth + 1 >= world.settings.max_depth || path.weight * share < world.settings.min_contribution) return {};
    return Branch{Ray{origin, direction, ray.time}, Path{path.depth + 1, path.bounces, path.weight * share}};
}

namespace {

// Share of the facets of a rough surface (GGX, width = roughness^2) that are not hidden
// by others, for a direction whose cosine with the normal is c (Smith).
double facets_visible(double width2, double c) { return 2 * c / (c + std::sqrt(width2 + (1 - width2) * c * c)); }

}  // namespace

std::optional<Branch> Surface::mirror(double roughness, double share) const {
    const Vec3& n = hit.normal;
    if (roughness <= 0) {
        const Vec3 reflected = reflect(dir, n);
        if (dot(reflected, n) <= 0) return {};  // went below the surface
        return follow(above, reflected, share);
    }
    // Rough surface: the ray bounces on one of the tiny mirrors the surface is made of.
    // Its normal `facet` is drawn around n with the GGX distribution (width: roughness^2).
    const double width = roughness * roughness, width2 = width * width;
    const double u1 = random_double(rng), u2 = random_double(rng);
    const double cos_tilt = std::sqrt((1 - u1) / (1 + (width2 - 1) * u1));
    const double sin_tilt = std::sqrt(std::max(0.0, 1 - cos_tilt * cos_tilt));
    Vec3 tangent, bitangent;
    make_basis(n, tangent, bitangent);
    const Vec3 facet = sin_tilt * std::cos(2 * kPi * u2) * tangent + sin_tilt * std::sin(2 * kPi * u2) * bitangent +
                       cos_tilt * n;
    const double towards_eye = dot(-dir, facet);
    if (towards_eye <= 0) return {};  // this facet is seen from behind
    const Vec3 reflected = reflect(dir, facet);
    const double out = dot(reflected, n), in = dot(-dir, n);
    if (out <= 0 || in <= 0) return {};  // went below the surface
    // Facets hide one another when seen or lit at a grazing angle (Smith shadowing).
    const double weight =
        std::min(2.0, facets_visible(width2, in) * facets_visible(width2, out) * towards_eye / (in * cos_tilt));
    // A blurred reflection cannot show the sun as a sharp point: without this limit,
    // the few rays that happen to find it would leave isolated white dots.
    auto branch = follow(above, reflected, share * weight);
    if (branch) {
        branch->weight = {weight, weight, weight};
        branch->limit = world.settings.bounce_limit;
    }
    return branch;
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

// A point of a lamp seen from the surface: is it worth a shadow ray, and how much of its
// light would arrive without shadow or fog. `ball` is where the point lies in the lamp's
// ball (a point of the unit ball).
struct Aim {
    Vec3 towards;      // unit vector to the point
    double facing = 0; // cosine of its angle with the normal
    double distance = 0;
    double share = 0;  // of the lamp's power
    bool lit = false;
};

Aim aim(const Surface& s, const Lamp& lamp, double gain, const Vec3& ball) {
    Aim a;
    const Point3 target = lamp.position + s.ray.time * lamp.shift + lamp.radius * ball;
    const Vec3 to_lamp = target - s.above;
    a.distance = to_lamp.length();
    if (a.distance < 1e-6) return a;
    a.towards = to_lamp / a.distance;
    a.facing = dot(s.hit.normal, a.towards);
    if (a.facing <= 0) return a;
    a.share = lamp.beam(-a.towards) / std::max(a.distance * a.distance, lamp.radius * lamp.radius);
    if (a.share <= 0) return a;
    // Lamps too far or too weak to matter here are not tested for shadows.
    a.lit = a.facing * a.share * brightest(lamp.power) * gain >= 1e-4;
    return a;
}

// Calls use(towards, facing, in) for the sun and each lamp lighting the surface: `towards`
// is the unit vector to the light, `facing` the cosine of its angle with the normal and
// `in` the light arriving, shadows and fog included. `gain`: the most the surface can
// send back of the light of a lamp (lamps too far or too weak to matter are skipped).
//
// With more lamps than `lamp_rays`, not every lamp gets a shadow ray: each one gets it
// with a chance in proportion to what it would bring here, `weigh(towards, facing)`
// (how much of the light coming from there the surface sends back) times the light
// arriving, so that `lamp_rays` rays are sent on average. The lamps that bring the
// most are always tested; the others, when they are, count for 1 / their chance, which
// keeps the light right on average.
template <class Weigh, class Use>
void each_light(const Surface& s, double gain, Weigh&& weigh, Use&& use) {
    const World& world = s.world;
    const Vec3& n = s.hit.normal;
    const Point3& origin = s.above;
    const double time = s.ray.time;

    const double facing_sun = dot(n, world.sun.direction);
    if (facing_sun > 0 && brightest(world.sun.light) > 0) {
        double dx, dy;
        random_in_unit_disc(s.rng, dx, dy);  // aim at a random point of the sun's disc
        const Vec3 towards_sun =
            unit_vector(world.sun.direction + world.sun.radius * (dx * world.sun.u + dy * world.sun.v));
        const Color sun = (world.sun.light * world.fog.transmittance(origin, towards_sun, kInfinity)) *
                          visibility(world, origin, towards_sun, time);
        if (brightest(sun) > 0) use(world.sun.direction, facing_sun, sun);
    }

    if (world.lamps.empty()) return;
    // Every lamp is aimed at the same place of its ball: one random point serves them all
    // (random numbers are what costs most here on a graphics processor). To choose, all
    // the lamps are aimed at first, to know what they would bring in all.
    const Vec3 ball = random_in_unit_sphere(s.rng);
    const int rays = world.settings.lamp_rays;
    const bool choose = rays > 0 && world.lamps.size() > static_cast<std::size_t>(rays);
    double total = 0;
    if (choose) {
        for (const Lamp& lamp : world.lamps) {
            const Aim a = aim(s, lamp, gain, ball);
            if (a.lit) total += weigh(a.towards, a.facing) * a.share * brightest(lamp.power);
        }
    }
    for (const Lamp& lamp : world.lamps) {
        const Aim a = aim(s, lamp, gain, ball);
        if (!a.lit) continue;
        double share = a.share;
        if (choose) {
            const double chance = std::min(1.0, rays * weigh(a.towards, a.facing) * share * brightest(lamp.power) / total);
            if (!(chance > 0)) continue;
            if (chance < 1) {
                if (random_double(s.rng) >= chance) continue;
                share /= chance;
            }
        }
        share *= world.fog.transmittance(origin, a.towards, a.distance);
        const Color in = (share * lamp.power) * visibility(world, origin, a.towards, time, a.distance - lamp.radius);
        if (brightest(in) > 0) use(a.towards, a.facing, in);
    }
}

// Glints of the sun and of the lamps on a rough glossy surface: the light sent towards
// the eye by the facets that happen to be tilted the right way. It is this that draws
// long trails of light on a wet road.
Color direct_gloss(const Surface& s, double roughness) {
    const Vec3& n = s.hit.normal;
    const double in = dot(-s.dir, n);
    if (in <= 0) return {0, 0, 0};
    const double width = std::max(0.02, roughness * roughness), width2 = width * width;
    Color sum{0, 0, 0};
    // The glint of a lamp can be far brighter than the lamp's light on a matte surface.
    // Share of the light coming from `towards` sent towards the eye.
    auto glint = [&](const Vec3& towards, double facing) {
        const double tilt = dot(n, unit_vector(towards - s.dir));  // cosine between the normal and the facet needed
        const double spread = tilt * tilt * (width2 - 1) + 1;
        const double facets = width2 / (kPi * spread * spread);     // how many facets are tilted that way
        return facets * facets_visible(width2, in) * facets_visible(width2, facing) / (4 * in);
    };
    each_light(s, 1 / (kPi * width2), glint,
               [&](const Vec3& towards, double facing, const Color& light) { sum += glint(towards, facing) * light; });
    return sum;
}

}  // namespace

// Light sent back by a matte surface: sun (with soft shadows), plus the light of the sky
// and of the surrounding objects, found by following one random ray.
Scatter shade_diffuse(const Surface& s) {
    const World& world = s.world;
    const Hit& hit = s.hit;
    const Material& m = s.material;
    const Vec3& dir = s.dir;
    const double time = s.ray.time;
    const Path& path = s.path;
    Rng& rng = s.rng;

    const Color albedo = m.color_at(hit.local, *world.objects.materials.tables);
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

    // How much of the light coming from `towards` the surface sends back (to choose the lamps).
    auto weigh = [&](const Vec3& towards, double facing) {
        const Vec3 halfway = unit_vector(towards - dir);
        double sent = facing * brightest(albedo);
        if (m.specular > 0) sent += m.specular * std::pow(std::max(0.0, dot(n, halfway)), m.specular_power);
        if (m.flakes > 0) {
            const double aligned = std::max(0.0, dot(flake_normal(m, hit.local, n), halfway));
            sent += m.flakes * std::pow(aligned, m.flake_power) * brightest(m.flake_color);
        }
        return sent;
    };
    each_light(s, brightest(albedo), weigh, receive);

    Scatter out;
    const double weight = path.weight * brightest(albedo);
    if (path.bounces < world.settings.bounces && path.depth + 1 < world.settings.max_depth && weight >= world.settings.min_contribution) {
        out.add(Branch{Ray{origin, random_matte_direction(n, rng), time}, Path{path.depth + 1, path.bounces + 1, weight},
                       albedo, world.settings.bounce_limit});
    } else {
        light += world.fill;
    }
    out.light = albedo * light + highlight;
    return out;
}

// Colored base under a varnish: reflects a little face-on, much more at grazing angles.
Scatter shade_paint(const Surface& s) {
    const Material& m = s.material;
    const double kr = m.shine + m.fresnel * (1.0 - m.shine) * std::pow(1.0 - s.cos_theta, 5);
    const Color varnish{kr, kr, kr};
    Scatter out = shade_diffuse(s);
    out.scale((1.0 - kr) * Color{1, 1, 1});
    if (s.sharp) {
        if (auto reflection = s.mirror(m.roughness, kr)) {
            reflection->weight = varnish * reflection->weight;
            out.add(reflection);
        }
        if (m.roughness > 0) out.light += kr * direct_gloss(s, m.roughness);
    }
    return out;
}

// Mirror tinted by the color, optionally blurred.
Scatter shade_metal(const Surface& s) {
    const Material& m = s.material;
    const Color tint = m.color_at(s.hit.local, *s.world.objects.materials.tables);
    Scatter out;
    out.add(s.mirror(m.roughness, brightest(tint)));
    if (s.sharp && m.roughness > 0) out.light = direct_gloss(s, m.roughness);
    return out.scale(tint);
}

// Window pane: the ray continues straight on, tinted, plus a reflection.
Scatter shade_thin_glass(const Surface& s) {
    const Material& m = s.material;
    const double kr = reflectance(s.cos_theta, 1.0 / m.ior);
    Scatter out;
    out.add(s.follow(s.below, s.dir, (1.0 - kr) * brightest(m.albedo)));
    out.scale((1.0 - kr) * m.albedo);
    if (s.sharp) {
        if (auto reflection = s.mirror(0.0, kr)) {
            reflection->weight = {kr, kr, kr};
            out.add(reflection);
        }
    }
    return out;
}

// Solid glass: the ray bends as it goes in or out, plus a reflection.
Scatter shade_glass(const Surface& s) {
    const Material& m = s.material;
    const double eta_ratio = s.hit.front_face ? 1.0 / m.ior : m.ior;
    const double sin_theta = std::sqrt(1.0 - s.cos_theta * s.cos_theta);
    const double tint = brightest(m.albedo);
    Scatter out;
    if (eta_ratio * sin_theta > 1.0) {  // total internal reflection
        out.add(s.mirror(0.0, tint));
        return out.scale(m.albedo);
    }

    // Both rays are followed, each with its physical weight (no sampling noise).
    const double kr = reflectance(s.cos_theta, eta_ratio);
    out.add(s.follow(s.below, refract(s.dir, s.hit.normal, eta_ratio), (1.0 - kr) * tint));
    out.scale((1.0 - kr) * Color{1, 1, 1});
    if (s.sharp) {
        if (auto reflection = s.mirror(0.0, kr * tint)) {
            reflection->weight = {kr, kr, kr};
            out.add(reflection);
        }
    }
    return out.scale(m.albedo);
}

Scatter shade(const Surface& s) {
    const Material& m = s.material;
    switch (m.type) {
        case Material::Type::Light: break;
        case Material::Type::Diffuse: return shade_diffuse(s);
        case Material::Type::Paint: return shade_paint(s);
        case Material::Type::Metal: return shade_metal(s);
        case Material::Type::ThinGlass: return shade_thin_glass(s);
        case Material::Type::Glass: return shade_glass(s);
    }
    Scatter glow;
    glow.light = m.albedo;
    return glow;
}
