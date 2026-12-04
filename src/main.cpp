// RayTracing — small ray tracer.
// Reads a scene description (data/scene.txt by default), renders it and writes the
// image as a PPM file.
//
// Usage: raytracing [scene.txt] [output.ppm] [width] [samples_per_pixel]
//        (width and samples, when given, override the values of the scene file)
//        raytracing scene.txt --eval "formula" ...
//        (prints the value of formulas written with the names of the scene file)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "config.h"
#include "expr.h"
#include "hdr_image.h"
#include "material.h"
#include "ray.h"
#include "scene_loader.h"
#include "shapes.h"
#include "vec3.h"

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kPi = std::numbers::pi;

using Rng = std::mt19937;

double random_double(Rng& rng) { return rng() * (1.0 / 4294967296.0); }  // in [0, 1)

Vec3 random_in_unit_sphere(Rng& rng) {
    while (true) {
        const Vec3 p{2 * random_double(rng) - 1, 2 * random_double(rng) - 1,
                     2 * random_double(rng) - 1};
        if (p.length_squared() < 1) return p;
    }
}

void random_in_unit_disc(Rng& rng, double& x, double& y) {
    do {
        x = 2 * random_double(rng) - 1;
        y = 2 * random_double(rng) - 1;
    } while (x * x + y * y >= 1);
}

// Two unit vectors perpendicular to n and to each other.
void make_basis(const Vec3& n, Vec3& a, Vec3& b) {
    a = unit_vector(cross(std::fabs(n.x) > 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0}, n));
    b = cross(n, a);
}

// Random direction above a surface, more often close to its normal n: this is how
// a matte surface receives its light.
Vec3 random_matte_direction(const Vec3& n, Rng& rng) {
    Vec3 a, b;
    make_basis(n, a, b);
    const double r = std::sqrt(random_double(rng)), angle = 2 * kPi * random_double(rng);
    return r * std::cos(angle) * a + r * std::sin(angle) * b + std::sqrt(std::max(0.0, 1 - r * r)) * n;
}

Vec3 reflect(const Vec3& v, const Vec3& n) { return v - 2 * dot(v, n) * n; }

Vec3 refract(const Vec3& uv, const Vec3& n, double eta_ratio) {
    const double cos_theta = std::min(dot(-uv, n), 1.0);
    const Vec3 perp = eta_ratio * (uv + cos_theta * n);
    const Vec3 parallel = -std::sqrt(std::fabs(1.0 - perp.length_squared())) * n;
    return perp + parallel;
}

// Schlick's approximation: share of light reflected by glass at a given angle.
double reflectance(double cosine, double eta_ratio) {
    double r0 = (1 - eta_ratio) / (1 + eta_ratio);
    r0 = r0 * r0;
    return r0 + (1 - r0) * std::pow(1 - cosine, 5);
}

double brightest(const Color& c) { return std::max({c.x, c.y, c.z}); }

Color limited(const Color& c, double limit) {
    return {std::min(c.x, limit), std::min(c.y, limit), std::min(c.z, limit)};
}

// Color of the sky in a direction: either a panoramic photo (key "image"), or the
// formulas "red", "green" and "blue" of the [sky] section.
class Sky {
public:
    Sky() = default;
    Sky(const Section& s, std::shared_ptr<const expr::Library> lib) : lib_(std::move(lib)) {
        if (s.has("image")) {
            // The path is relative to the folder of the scene file.
            const auto path = std::filesystem::path(s.file).parent_path() / s.text("image");
            image_ = HdrImage::load(path.string(), s.where_of("image"));
            rotation_ = s.number("image_rotation", 0.0) * kPi / 180.0;
            strength_ = s.number("image_strength", 1.0);
            limit_ = s.number("image_limit", 1e30);
            report_brightest(path.filename().string());
            return;
        }
        block_ = lib_->make_block({"x", "y", "z"}, s.lets());
        red_ = lib_->compile(s.text("red"), block_.names, s.where_of("red"));
        green_ = lib_->compile(s.text("green"), block_.names, s.where_of("green"));
        blue_ = lib_->compile(s.text("blue"), block_.names, s.where_of("blue"));
    }

    Color at(const Vec3& direction) const {
        if (image_.width > 0) return from_image(direction);
        double slots[expr::kMaxSlots];
        slots[0] = direction.x;
        slots[1] = direction.y;
        slots[2] = direction.z;
        lib_->run_block(block_, slots);
        return {std::max(0.0, lib_->run(red_, slots)), std::max(0.0, lib_->run(green_, slots)),
                std::max(0.0, lib_->run(blue_, slots))};
    }

private:
    // The photo is a panorama: its width covers a full turn, its height goes from
    // straight up (top row) to straight down. Its left edge is at the angle
    // image_rotation, turning from +X (front of the car) towards +Z.
    Color from_image(const Vec3& d) const {
        const double turn = (std::atan2(d.z, d.x) - rotation_) / (2 * kPi);
        const double fx = (turn - std::floor(turn)) * image_.width - 0.5;
        const double fy = (0.5 - std::asin(std::clamp(d.y, -1.0, 1.0)) / kPi) * image_.height - 0.5;
        const int x0 = static_cast<int>(std::floor(fx)), y0 = static_cast<int>(std::floor(fy));
        const double tx = fx - x0, ty = fy - y0;
        Color c{0, 0, 0};
        for (int j = 0; j < 2; ++j) {
            const int y = std::clamp(y0 + j, 0, image_.height - 1);
            for (int i = 0; i < 2; ++i) {
                const int x = ((x0 + i) % image_.width + image_.width) % image_.width;
                const float* p = &image_.rgb[(static_cast<std::size_t>(y) * image_.width + x) * 3];
                const double weight = (i ? tx : 1 - tx) * (j ? ty : 1 - ty);
                c += weight * Color{p[0], p[1], p[2]};
            }
        }
        c *= strength_;
        return {std::min(c.x, limit_), std::min(c.y, limit_), std::min(c.z, limit_)};
    }

    // Tells where the brightest point of the photo (normally the sun) ends up.
    void report_brightest(const std::string& name) const {
        std::size_t best = 0;
        double best_value = -1;
        for (std::size_t i = 0; i < image_.rgb.size(); i += 3) {
            const double v = image_.rgb[i] + image_.rgb[i + 1] + image_.rgb[i + 2];
            if (v > best_value) {
                best_value = v;
                best = i / 3;
            }
        }
        const double x = best % image_.width + 0.5, y = best / image_.width + 0.5;
        const double azimuth = (x / image_.width * 2 * kPi + rotation_) * 180 / kPi;
        const double height = (0.5 - y / image_.height) * 180;
        std::clog << "Sky image " << name << " (" << image_.width << 'x' << image_.height
                  << "): brightest point at azimuth " << std::lround(std::fmod(azimuth + 720, 360))
                  << " deg, height " << std::lround(height) << " deg\n";
    }

    std::shared_ptr<const expr::Library> lib_;
    expr::Library::Block block_;  // x, y, z (direction), then the "let" values of the section
    expr::Program red_, green_, blue_;
    HdrImage image_;
    double rotation_ = 0, strength_ = 1, limit_ = 1e30;
};

// A lamp of the [light] sections: a small glowing ball, lighting in every direction or,
// with a direction, as a spotlight (headlights, street lamps).
struct Lamp {
    Point3 position;
    Color power;          // color * intensity: light received at 1 m, facing the lamp
    double radius = 0.05; // size of the ball: softness of the shadows
    bool spot = false;
    Vec3 direction{0, -1, 0};
    double cos_inner = 1, cos_outer = 1;  // full light inside the inner cone, none outside the outer one
    Vec3 shift{0, 0, 0};  // distance covered while the picture is taken (motion blur)
    bool cut = false;     // dipped headlight: nothing is sent above a given slope...
    double cut_low = 0, cut_high = 0;  // ...full light below `cut_low`, none above `cut_high` (sines)

    // Share of the lamp's light sent in the direction `out` (unit vector): 1 in the beam, 0 outside.
    double beam(const Vec3& out) const {
        double share = 1;
        if (spot) {
            const double c = dot(out, direction);
            if (c <= cos_outer) return 0;
            if (c < cos_inner) {
                const double s = (c - cos_outer) / (cos_inner - cos_outer);
                share = s * s * (3 - 2 * s);
            }
        }
        if (cut) {
            if (out.y >= cut_high) return 0;
            if (out.y > cut_low) {
                const double s = (cut_high - out.y) / (cut_high - cut_low);
                share *= s * s * (3 - 2 * s);
            }
        }
        return share;
    }
};

// Fog ([fog] section): light is dimmed along every ray, and the fog itself glows with the
// light it scatters (halos and beams of the lamps, glow of the sky).
struct Fog {
    bool on = false;
    double density = 0;    // share of the light stopped per meter, at the height `base`
    double height = 0;     // the fog thins by e^-1 every `height` meters upwards (0 = same everywhere)
    double base = 0;
    Color color{1, 1, 1};  // share of the stopped light that is scattered (the rest is absorbed)
    double anisotropy = 0; // -1..1: how much the light keeps going forward when scattered (0 = every way)
    double range = 1000;   // fog only up to this distance from the start of each ray
    Color ambient{0, 0, 0};// light coming from everywhere (sky) that the fog scatters

    double density_at(double y) const { return height > 0 ? density * std::exp(-(y - base) / height) : density; }

    // Integral of the density along the ray from `o`, unit direction `d`, over `distance` meters.
    double optical_depth(const Point3& o, const Vec3& d, double distance) const {
        distance = std::min(distance, range);
        if (height <= 0) return density * distance;
        const double k = d.y / height;
        const double start = density_at(o.y);
        if (std::abs(k * distance) < 1e-6) return start * distance;
        return start * (1 - std::exp(-k * distance)) / k;
    }
    // Share of the light that gets through `distance` meters of fog.
    double transmittance(const Point3& o, const Vec3& d, double distance) const {
        return on ? std::exp(-optical_depth(o, d, distance)) : 1.0;
    }
    // Henyey-Greenstein phase function: share of the light scattered by an angle whose cosine is c.
    double phase(double c) const {
        const double g = anisotropy, denom = 1 + g * g - 2 * g * c;
        return (1 - g * g) / (4 * kPi * denom * std::sqrt(denom));
    }
};

// Everything the renderer needs besides the camera.
struct World {
    Scene objects;
    int max_depth;            // longest chain of rays (reflections, panes of glass, bounces)
    double epsilon;           // avoids a ray re-hitting the surface it starts on
    double min_contribution;  // rays that would change the pixel by less than this are not traced

    Sky sky;
    Vec3 sun_dir;      // unit vector towards the sun
    Vec3 sun_u, sun_v; // unit vectors across the sun's disc
    double sun_radius; // size of the disc (tangent of its angular radius): softness of the shadows
    Color sun_light;   // light received from the sun by a surface facing it
    Color sun_color;   // sun as seen in reflections...
    double sun_glow, sun_size;

    int bounces;         // how many times the light of the sky is followed from matte surface to matte surface
    double bounce_limit; // brightest light a bounce can bring (avoids isolated white dots)
    Color fill;          // light assumed to come from everywhere once the bounces are used up
    std::vector<Lamp> lamps;
    Fog fog;
};

// A ray's place in the chain of rays that started at the camera.
struct Path {
    int depth = 0;      // rays already traced before this one
    int bounces = 0;    // of which bounces on matte surfaces
    double weight = 1;  // share of the pixel's color this ray can still account for
};

std::optional<Hit> closest_hit(const World& world, const Ray& r) {
    std::optional<Hit> best;
    double closest = kInfinity;
    for (const auto& shape : world.objects) {
        if (auto h = shape->intersect(r, world.epsilon, closest)) {
            closest = h->t;
            best = h;
        }
    }
    return best;
}

// Share of the sunlight (per color) that reaches the point: 0 in the shadow, tinted behind glass.
Color visibility(const World& world, const Point3& from, const Vec3& towards_light, double time,
                 double distance = kInfinity) {
    Color through{1, 1, 1};
    const Ray r{from, towards_light, time};
    for (const auto& shape : world.objects) {
        through = through * shape->transmittance(r, world.epsilon, distance);
        if (brightest(through) <= 0) break;
    }
    return through;
}

// The sun itself is only shown to the rays that come straight from the camera or from
// mirror-like reflections: matte surfaces already receive its light directly.
Color sky_color(const World& world, const Vec3& dir, bool with_sun) {
    Color c = world.sky.at(dir);
    if (with_sun) {
        const double facing = dot(dir, world.sun_dir);
        if (facing > 0) c += (world.sun_glow * std::pow(facing, world.sun_size)) * world.sun_color;
    }
    return c;
}

// What a camera ray first meets: guides the removal of the grain (see `denoise`).
struct Guide {
    bool surface = false;  // false: sky or a light, which are left untouched
    Color albedo{0, 0, 0};
    Vec3 normal{0, 0, 0};
    Point3 position{0, 0, 0};
    double depth = 0;
};

Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide = nullptr);

// Direction of the metal flake found at point p (one flake per small cube of space).
Vec3 flake_normal(const Material& m, const Point3& p, const Vec3& n) {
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
Color shade_matte(const World& world, const Hit& hit, const Material& m, const Vec3& dir, double time,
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
Color trace_clear(const World& world, const Ray& r, const Path& path, Rng& rng, double& distance, Guide* guide) {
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
Color fog_glow(const World& world, const Ray& r, const Vec3& dir, double distance, bool with_lights, Rng& rng) {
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

Color trace(const World& world, const Ray& r, const Path& path, Rng& rng, Guide* guide) {
    double distance;
    const Color seen = trace_clear(world, r, path, rng, distance, guide);
    if (!world.fog.on) return seen;
    const Vec3 dir = unit_vector(r.direction);
    const double through = std::exp(-world.fog.optical_depth(r.origin, dir, distance));
    return through * seen + fog_glow(world, r, dir, distance, path.bounces == 0, rng);
}

// Gaussian blur of an image (any pixel type that can be added and scaled).
// `sigma` is the width of the blur, in pixels.
template <class Pixel>
void gaussian_blur(std::vector<Pixel>& image, int width, int height, double sigma) {
    sigma = std::max(1.0, sigma);
    const int radius = static_cast<int>(std::ceil(3 * sigma));
    std::vector<double> kernel(radius + 1);
    double total = 0;
    for (int i = 0; i <= radius; ++i) {
        kernel[i] = std::exp(-0.5 * i * i / (sigma * sigma));
        total += (i == 0 ? 1 : 2) * kernel[i];
    }
    for (double& k : kernel) k /= total;

    std::vector<Pixel> pass(image.size());
    auto blur = [&](const std::vector<Pixel>& from, std::vector<Pixel>& to, int step_x, int step_y) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                Pixel sum{};
                for (int k = -radius; k <= radius; ++k) {
                    const int sx = std::clamp(x + k * step_x, 0, width - 1);
                    const int sy = std::clamp(y + k * step_y, 0, height - 1);
                    sum += kernel[std::abs(k)] * from[static_cast<std::size_t>(sy) * width + sx];
                }
                to[static_cast<std::size_t>(y) * width + x] = sum;
            }
        }
    };
    blur(image, pass, 1, 0);
    blur(pass, image, 0, 1);
}

// Soft glow around the parts of the image that are brighter than white, as a camera lens
// produces. `size` is the width of the glow, as a fraction of the image height.
void add_bloom(std::vector<Color>& image, int width, int height, double strength, double size) {
    auto excess = [](double c) { return std::clamp(c - 1.0, 0.0, 20.0); };
    std::vector<Color> bright(image.size());
    for (std::size_t i = 0; i < image.size(); ++i)
        bright[i] = {excess(image[i].x), excess(image[i].y), excess(image[i].z)};
    gaussian_blur(bright, width, height, size * height);
    for (std::size_t i = 0; i < image.size(); ++i) image[i] += strength * bright[i];
}

double luminance(const Color& c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }

// "HDR photo" look (local tone mapping): the large differences of brightness between
// areas are reduced by `compress` (0 = unchanged, 1 = everything at the same level),
// while the small details are strengthened by `detail` (0 = unchanged). The areas are
// measured over `size` (fraction of the image height). `saturation` scales the colors.
void hdr_look(std::vector<Color>& image, int width, int height, double compress, double detail, double size,
              double saturation) {
    const double floor = 1e-4;
    std::vector<double> log_l(image.size()), base(image.size());
    double mean = 0;
    for (std::size_t i = 0; i < image.size(); ++i) {
        log_l[i] = std::log(luminance(image[i]) + floor);
        mean += log_l[i];
    }
    mean /= static_cast<double>(image.size());
    base = log_l;
    gaussian_blur(base, width, height, size * height);

    for (std::size_t i = 0; i < image.size(); ++i) {
        const double wanted = mean + (base[i] - mean) * (1 - compress) + (log_l[i] - base[i]) * (1 + detail);
        // Limited, so that the grain of very dark areas is not blown up.
        const double scale = std::clamp(std::exp(wanted - log_l[i]), 0.25, 6.0);
        Color c = scale * image[i];
        const double l = luminance(c);
        c = l * Color{1, 1, 1} + saturation * (c - l * Color{1, 1, 1});
        image[i] = {std::max(0.0, c.x), std::max(0.0, c.y), std::max(0.0, c.z)};
    }
}

// Removes the grain left by the random sampling, without blurring the picture: each pixel
// is averaged with the neighbors that show the same surface (same color, same orientation,
// same plane), and only as much as the pixel is noisy (`variance` of its samples).
// Edge-avoiding wavelet filter, as in "SVGF". Sky and lights are left untouched.
void denoise(std::vector<Color>& image, int width, int height, const std::vector<Guide>& guides,
             std::vector<double> variance, double strength, int passes) {
    const std::size_t count = image.size();
    auto at = [&](int x, int y) { return static_cast<std::size_t>(y) * width + x; };

    // Isolated dots far brighter than everything around them, on noisy pixels: brought back
    // to the level of their neighbors first, so that they do not spread.
    {
        const std::vector<Color> before = image;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t p = at(x, y);
                if (!guides[p].surface) continue;
                const double l = luminance(before[p]);
                if (!(variance[p] > 0.09 * l * l)) continue;
                double around = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int qx = x + dx, qy = y + dy;
                        if ((dx == 0 && dy == 0) || qx < 0 || qy < 0 || qx >= width || qy >= height) continue;
                        around = std::max(around, luminance(before[at(qx, qy)]));
                    }
                }
                if (l > 2 * around && l > 0) {
                    const double scale = 2 * around / l;
                    image[p] *= scale;
                    variance[p] *= scale * scale;
                }
            }
        }
    }
    gaussian_blur(variance, width, height, 1.0);

    const double kernel[3] = {3.0 / 8, 1.0 / 4, 1.0 / 16};
    std::vector<Color> next(count);
    std::vector<double> next_variance(count);
    for (int pass = 0; pass < passes; ++pass) {
        const int step = 1 << pass;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t p = at(x, y);
                const Guide& gp = guides[p];
                if (!gp.surface) {
                    next[p] = image[p];
                    next_variance[p] = variance[p];
                    continue;
                }
                const double lp = luminance(image[p]);
                const double tolerance = strength * 4 * std::sqrt(std::max(variance[p], 0.0)) + 1e-6;
                const double plane_tolerance = 0.01 * gp.depth + 0.005;
                const double albedo_p = gp.albedo.length_squared();
                Color sum{0, 0, 0};
                double weights = 0, sum_variance = 0;
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        const int qx = x + dx * step, qy = y + dy * step;
                        if (qx < 0 || qy < 0 || qx >= width || qy >= height) continue;
                        const std::size_t q = at(qx, qy);
                        const Guide& gq = guides[q];
                        if (!gq.surface) continue;
                        double w = kernel[std::abs(dx)] * kernel[std::abs(dy)];
                        if (q != p) {
                            const double facing = std::max(0.0, dot(gp.normal, gq.normal));
                            const double off_plane = std::abs(dot(gp.normal, gq.position - gp.position));
                            const double albedo_gap = (gp.albedo - gq.albedo).length_squared() /
                                                      (0.1 * std::max(albedo_p, gq.albedo.length_squared()) + 1e-4);
                            w *= std::pow(facing, 64) *
                                 std::exp(-off_plane / plane_tolerance - albedo_gap -
                                          std::abs(lp - luminance(image[q])) / tolerance);
                        }
                        sum += w * image[q];
                        sum_variance += w * w * variance[q];
                        weights += w;
                    }
                }
                next[p] = sum / weights;
                next_variance[p] = sum_variance / (weights * weights);
            }
        }
        image.swap(next);
        variance.swap(next_variance);
    }
}

// Thin rays of light around the very bright points, as the blades of a lens diaphragm
// produce (diffraction). `rays` lines cross each bright point; `size` is their length,
// as a fraction of the image height; `angle` (radians) turns the whole star.
std::vector<Color> glare_layer(const std::vector<Color>& image, int width, int height, int rays, double size,
                               double angle) {
    std::vector<Color> layer(image.size());
    const double reach = std::max(1.0, size * height / 3);  // the rays fade by e^-1 every `reach` pixels
    const int radius = static_cast<int>(std::ceil(4 * reach));
    double total = 0;
    for (int k = -radius; k <= radius; ++k) total += std::exp(-std::abs(k) / reach);
    auto excess = [](double c) { return std::clamp(c - 1.0, 0.0, 20.0); };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const Color& c = image[static_cast<std::size_t>(y) * width + x];
            const Color bright{excess(c.x), excess(c.y), excess(c.z)};
            if (brightest(bright) <= 0) continue;
            for (int r = 0; r < rays; ++r) {
                const double a = angle + kPi * r / rays, dx = std::cos(a), dy = std::sin(a);
                for (int k = -radius; k <= radius; ++k) {
                    const int qx = static_cast<int>(std::lround(x + k * dx));
                    const int qy = static_cast<int>(std::lround(y + k * dy));
                    if (qx < 0 || qy < 0 || qx >= width || qy >= height) continue;
                    layer[static_cast<std::size_t>(qy) * width + qx] +=
                        (std::exp(-std::abs(k) / reach) / (total * rays)) * bright;
                }
            }
        }
    }
    return layer;
}

// Colored fringes towards the corners (the lens does not bend every color alike): the
// red image is slightly larger than the green one, the blue one slightly smaller.
// `amount` is the difference of size (0.002 = 0.2 %).
void chromatic_aberration(std::vector<Color>& image, int width, int height, double amount) {
    const std::vector<Color> before = image;
    const double cx = (width - 1) / 2.0, cy = (height - 1) / 2.0;
    auto sample = [&](double x, double y) {  // bilinear
        x = std::clamp(x, 0.0, width - 1.0);
        y = std::clamp(y, 0.0, height - 1.0);
        const int x0 = std::min(static_cast<int>(x), width - 2), y0 = std::min(static_cast<int>(y), height - 2);
        const double fx = x - x0, fy = y - y0;
        auto px = [&](int i, int j) -> const Color& { return before[static_cast<std::size_t>(j) * width + i]; };
        return (1 - fy) * ((1 - fx) * px(x0, y0) + fx * px(x0 + 1, y0)) +
               fy * ((1 - fx) * px(x0, y0 + 1) + fx * px(x0 + 1, y0 + 1));
    };
    if (width < 2 || height < 2) return;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double dx = x - cx, dy = y - cy;
            Color& c = image[static_cast<std::size_t>(y) * width + x];
            c.x = sample(cx + dx / (1 + amount), cy + dy / (1 + amount)).x;
            c.z = sample(cx + dx * (1 + amount), cy + dy * (1 + amount)).z;
        }
    }
}

// Corners darker than the center, as with a real lens. `amount`: 0 = none, 1 = black corners.
void vignette(std::vector<Color>& image, int width, int height, double amount) {
    const double cx = (width - 1) / 2.0, cy = (height - 1) / 2.0, corner = cx * cx + cy * cy;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double r2 = ((x - cx) * (x - cx) + (y - cy) * (y - cy)) / corner;
            image[static_cast<std::size_t>(y) * width + x] *= 1 - amount * r2 * r2;  // gentle, then quick in the corners
        }
    }
}

// Film grain: fine, even noise added to the finished picture (values 0..1), a little
// stronger in the mid-tones. Always the same for a given image size.
void film_grain(std::vector<Color>& image, int width, int height, double amount) {
    std::vector<double> grain(image.size());
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            grain[static_cast<std::size_t>(y) * width + x] =
                expr::lattice_hash(x, y, 7919) * (2.0 / 4294967295.0) - 1.0;
    gaussian_blur(grain, width, height, 1.0);  // grains slightly larger than a pixel
    // Added to the values as the screen shows them (after gamma), so that the grain is
    // as visible in the shadows as in the lights, not stronger.
    auto shown = [](double c) { return std::pow(std::clamp(c, 0.0, 1.0), 1.0 / 2.2); };
    auto light = [](double c) { return std::pow(std::clamp(c, 0.0, 1.0), 2.2); };
    for (std::size_t i = 0; i < image.size(); ++i) {
        Color& c = image[i];
        const double l = shown(luminance(c));
        const double g = amount * 3.5 * grain[i] * (0.5 + 2.0 * l * (1 - l));
        c = {light(shown(c.x) + g), light(shown(c.y) + g), light(shown(c.z) + g)};
    }
}

// Film-like response: keeps the detail of very bright areas instead of clipping them.
double filmic(double c) {
    c = std::max(0.0, c);
    return std::clamp(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
}

// Light value 0..1 -> 0..255 with gamma correction (what screens expect).
unsigned char to_byte(double c) {
    return static_cast<unsigned char>(255.999 * std::pow(std::clamp(c, 0.0, 1.0), 1.0 / 2.2));
}

// [light] sections. "repeat = k n" makes n lamps (k = 0, 1, 2... in the formulas),
// "mirror = yes" adds the mirror image (z -> -z) of each one.
std::vector<Lamp> load_lamps(const Config& config) {
    std::vector<Lamp> lamps;
    const expr::Library& lib = config.library();
    for (const Section* s : config.all("light")) {
        auto add = [&] {
            Lamp lamp;
            lamp.position = s->vec3("position");
            lamp.power = s->number("intensity") * s->vec3("color");
            lamp.radius = s->number("radius", 0.05);
            if (lamp.radius <= 0) throw ConfigError(s->where_of("radius") + " 'radius' must be positive");
            if (s->has("direction")) {
                lamp.spot = true;
                lamp.direction = unit_vector(s->vec3("direction"));
                const double cone = s->number("cone"), soft = s->number("cone_softness", 5.0);
                if (!(cone > 0 && cone < 180) || soft < 0)
                    throw ConfigError(s->where_of("cone") + " 'cone' must be between 0 and 180 degrees");
                lamp.cos_inner = std::cos(std::max(0.0, cone - soft) * kPi / 180.0);
                lamp.cos_outer = std::cos(std::min(179.9, cone + soft) * kPi / 180.0);
                if (lamp.cos_inner <= lamp.cos_outer) lamp.cos_inner = lamp.cos_outer + 1e-6;
            }
            if (s->has("cut_above")) {
                // "cut_above = degrees": slope above which the lamp sends nothing (negative =
                // below the horizontal), blurred over "cut_softness" degrees on each side.
                const double top = s->number("cut_above"), soft = std::max(0.01, s->number("cut_softness", 0.5));
                if (!(top > -89 && top < 89)) throw ConfigError(s->where_of("cut_above") + " 'cut_above' must be between -89 and 89 degrees");
                lamp.cut = true;
                lamp.cut_low = std::sin((top - soft) * kPi / 180.0);
                lamp.cut_high = std::sin((top + soft) * kPi / 180.0);
            }
            if (const auto motion = motion_of(config, *s)) {
                if (motion->spin != 0)
                    throw ConfigError(s->where_of("motion") + " a light can slide ('shift') but not spin");
                lamp.shift = motion->shift;
            }
            lamps.push_back(lamp);
            if (s->flag("mirror", false)) {
                lamp.position.z = -lamp.position.z;
                lamp.direction.z = -lamp.direction.z;
                lamps.push_back(lamp);
            }
        };
        if (!s->has("repeat")) {
            add();
            continue;
        }
        const auto words = s->words("repeat");
        const std::string where = s->where_of("repeat");
        if (words.size() != 2) throw ConfigError(where + " 'repeat' expects a name and a count, e.g. repeat = k 5");
        const double count = lib.constant(words[1], where);
        if (!(count >= 1 && count <= 10000) || count != std::floor(count))
            throw ConfigError(where + " the count of 'repeat' must be a whole number, at least 1");
        for (int k = 0; k < static_cast<int>(count); ++k) {
            lib.set_loop_variable(words[0], k, where);
            add();
        }
        lib.clear_loop_variable(words[0]);
    }
    return lamps;
}

int render(int argc, char* argv[]) {
    const char* scene_path = argc > 1 ? argv[1] : "data/scene.txt";
    const char* output = argc > 2 ? argv[2] : "render.ppm";

    const Config config = Config::load(scene_path);

    if (argc > 2 && std::string(argv[2]) == "--eval") {
        for (int i = 3; i < argc; ++i)
            std::cout << argv[i] << " = " << config.library().constant(argv[i], "command line") << '\n';
        return 0;
    }

    // Render settings (command line overrides the file).
    const Section& render_cfg = config.get("render");
    int width = render_cfg.integer("width");
    int height = render_cfg.integer("height");
    int samples_per_pixel = render_cfg.integer("samples");
    if (width < 1 || height < 1) throw ConfigError(render_cfg.where() + " width and height must be positive");
    if (argc > 3) {  // keep the image proportions of the file
        const int w = std::max(16, std::atoi(argv[3]));
        height = std::max(1, static_cast<int>(std::lround(static_cast<double>(height) * w / width)));
        width = w;
    }
    if (argc > 4) samples_per_pixel = std::atoi(argv[4]);
    samples_per_pixel = std::max(1, samples_per_pixel);

    const double exposure = render_cfg.number("exposure", 1.0);
    const std::string tone = render_cfg.has("tone") ? render_cfg.text("tone") : "film";
    if (tone != "film" && tone != "plain")
        throw ConfigError(render_cfg.where_of("tone") + " 'tone' must be film or plain");
    const double bloom = render_cfg.number("bloom", 0.0);
    const double bloom_size = render_cfg.number("bloom_size", 0.012);
    const double hdr = render_cfg.number("hdr", 0.0);
    const double hdr_detail = render_cfg.number("hdr_detail", 0.3);
    const double hdr_size = render_cfg.number("hdr_size", 0.05);
    const double saturation = render_cfg.number("saturation", 1.0);
    const double glare = render_cfg.number("glare", 0.0);
    const double glare_size = render_cfg.number("glare_size", 0.08);
    const int glare_rays = render_cfg.integer("glare_rays", 3);
    const double glare_angle = render_cfg.number("glare_angle", 15.0) * kPi / 180.0;
    const double aberration = render_cfg.number("chromatic_aberration", 0.0);
    const double vignette_amount = render_cfg.number("vignette", 0.0);
    const double grain = render_cfg.number("grain", 0.0);
    if (glare < 0 || glare_size <= 0 || glare_rays < 1 || glare_rays > 8)
        throw ConfigError(render_cfg.where_of("glare") + " 'glare' needs a positive size and 1 to 8 rays");
    if (aberration < 0 || aberration > 0.05)
        throw ConfigError(render_cfg.where_of("chromatic_aberration") + " 'chromatic_aberration' must be between 0 and 0.05");
    if (vignette_amount < 0 || vignette_amount > 1)
        throw ConfigError(render_cfg.where_of("vignette") + " 'vignette' must be between 0 and 1");
    if (grain < 0) throw ConfigError(render_cfg.where_of("grain") + " 'grain' cannot be negative");
    const double denoise_strength = render_cfg.number("denoise", 0.0);
    const int denoise_passes = render_cfg.integer("denoise_passes", 5);
    if (denoise_strength < 0) throw ConfigError(render_cfg.where_of("denoise") + " 'denoise' cannot be negative");
    if (denoise_passes < 1 || denoise_passes > 8)
        throw ConfigError(render_cfg.where_of("denoise_passes") + " 'denoise_passes' must be between 1 and 8");
    if (hdr < 0 || hdr > 1) throw ConfigError(render_cfg.where_of("hdr") + " 'hdr' must be between 0 and 1");
    if (hdr_size <= 0) throw ConfigError(render_cfg.where_of("hdr_size") + " 'hdr_size' must be positive");

    World world;
    world.max_depth = render_cfg.integer("max_depth");
    world.epsilon = render_cfg.number("epsilon");
    world.min_contribution = render_cfg.number("min_contribution", 0.01);
    {
        const Section& s = config.get("sky");
        world.sky = Sky(s, config.shared_library());
        world.sun_dir = unit_vector(s.vec3("sun_direction"));
        make_basis(world.sun_dir, world.sun_u, world.sun_v);
        world.sun_color = s.vec3("sun_color");
        world.sun_glow = s.number("sun_glow");
        world.sun_size = s.number("sun_size");

        // Average light of the sky, used where the bounces are no longer followed
        // (about half of the sky is assumed to be hidden).
        Rng rng{7};
        Color sum{0, 0, 0};
        const int probes = 4096;
        for (int i = 0; i < probes; ++i) sum += world.sky.at(random_matte_direction({0, 1, 0}, rng));
        world.fill = 0.5 * sum / probes;
    }
    {
        const Section& s = config.get("lighting");
        world.sun_light = s.number("sun") * world.sun_color;
        world.sun_radius = std::tan(s.number("sun_softness", 0.3) * kPi / 180.0);
        world.bounces = s.integer("bounces", 2);
        world.bounce_limit = s.number("bounce_limit", 4.0);
    }
    world.lamps = load_lamps(config);
    if (const auto fogs = config.all("fog"); !fogs.empty()) {
        const Section& s = *fogs.back();
        Fog& fog = world.fog;
        fog.on = true;
        fog.density = s.number("density");
        fog.height = s.number("height", 0.0);
        fog.base = s.number("base", 0.0);
        fog.color = s.has("color") ? s.vec3("color") : Color{1, 1, 1};
        fog.anisotropy = s.number("anisotropy", 0.0);
        fog.range = s.number("range", 1000.0);
        // By default the fog is lit by the average light of the sky.
        fog.ambient = s.has("ambient") ? s.vec3("ambient") : 2.0 * world.fill;
        if (fog.density < 0) throw ConfigError(s.where_of("density") + " 'density' cannot be negative");
        if (fog.height < 0) throw ConfigError(s.where_of("height") + " 'height' cannot be negative");
        if (!(fog.anisotropy > -1 && fog.anisotropy < 1))
            throw ConfigError(s.where_of("anisotropy") + " 'anisotropy' must be between -1 and 1 (excluded)");
        if (fog.range <= 0) throw ConfigError(s.where_of("range") + " 'range' must be positive");
    }

    // Camera: placed at look_from, aimed at look_at, vertical field of view in degrees.
    // With an aperture, only what lies at the focus distance is perfectly sharp.
    const Section& cam = config.get("camera");
    const Point3 look_from = cam.vec3("look_from");
    const Point3 look_at = cam.vec3("look_at");
    const double vfov = cam.number("fov");
    const Vec3 vup = cam.vec3("up");
    const double lens_radius = cam.number("aperture", 0.0) / 2;
    const double focus = cam.number("focus_distance", (look_from - look_at).length());
    if (focus <= 0) throw ConfigError(cam.where() + " the focus distance must be positive");

    const double viewport_height = 2.0 * std::tan(vfov * kPi / 180.0 / 2.0) * focus;
    const double viewport_width = viewport_height * (static_cast<double>(width) / height);

    const Vec3 w = unit_vector(look_from - look_at);  // camera looks along -w
    const Vec3 u = unit_vector(cross(vup, w));        // camera right
    const Vec3 v = cross(w, u);                       // camera up

    // The pixels are laid out on the plane that is in focus.
    const Vec3 pixel_du = viewport_width * u / width;
    const Vec3 pixel_dv = viewport_height * -v / height;
    const Point3 pixel00 = look_from - focus * w - (width / 2.0) * pixel_du - (height / 2.0) * pixel_dv;

    BuiltScene built = build_scene(config);
    const std::size_t triangles = built.triangles;
    world.objects = std::move(built.shapes);

    config.report_unused(std::clog, kKnownSectionTypes);

    // Render rows in parallel. Each row has its own random seed, so the image is
    // identical on every run, whatever the number of threads.
    const unsigned thread_count = std::max(1u, std::thread::hardware_concurrency());
    std::clog << "Rendering " << scene_path << ": " << width << 'x' << height << ", " << samples_per_pixel
              << " samples/pixel, " << triangles << " triangles, " << world.lamps.size() << " lamps, "
              << thread_count << " threads\n";
    const auto start = std::chrono::steady_clock::now();

    // The first samples of a pixel are spread on a regular grid (cleaner edges).
    const int grid = static_cast<int>(std::sqrt(static_cast<double>(samples_per_pixel)));

    std::vector<Color> image(static_cast<std::size_t>(width) * height);
    // For the removal of the grain: what each pixel shows, and how noisy it is.
    std::vector<Guide> guides(denoise_strength > 0 ? image.size() : 0);
    std::vector<double> variance(guides.size());
    std::atomic<int> next_row{0}, rows_done{0};
    std::mutex progress_mutex;
    auto worker = [&] {
        for (int j; (j = next_row.fetch_add(1)) < height;) {
            Rng rng{static_cast<Rng::result_type>(1000 + j)};
            for (int i = 0; i < width; ++i) {
                Color sum{0, 0, 0};
                Guide seen;          // sums over the samples that met a surface
                int on_surface = 0;
                double sum_l = 0, sum_l2 = 0;
                for (int s = 0; s < samples_per_pixel; ++s) {
                    double du = random_double(rng), dv = random_double(rng);
                    if (s < grid * grid) {
                        du = (s % grid + du) / grid;
                        dv = (s / grid + dv) / grid;
                    }
                    const Point3 target = pixel00 + (i + du) * pixel_du + (j + dv) * pixel_dv;
                    Point3 origin = look_from;
                    if (lens_radius > 0) {
                        double lx, ly;
                        random_in_unit_disc(rng, lx, ly);
                        origin += lens_radius * (lx * u + ly * v);
                    }
                    // Each sample is taken at its own moment of the exposure, spread evenly.
                    const double time = (s * 7919LL % samples_per_pixel + random_double(rng)) / samples_per_pixel - 0.5;
                    Guide guide;
                    const Color c = trace(world, Ray{origin, target - origin, time}, Path{}, rng,
                                          guides.empty() ? nullptr : &guide);
                    if (!std::isfinite(c.x + c.y + c.z)) continue;
                    sum += c;
                    if (guides.empty()) continue;
                    const double l = luminance(c);
                    sum_l += l;
                    sum_l2 += l * l;
                    if (guide.surface) {
                        ++on_surface;
                        seen.albedo += guide.albedo;
                        seen.normal += guide.normal;
                        seen.position += guide.position;
                        seen.depth += guide.depth;
                    }
                }
                const std::size_t pixel = static_cast<std::size_t>(j) * width + i;
                image[pixel] = sum / samples_per_pixel;
                if (!guides.empty()) {
                    const double n = samples_per_pixel, mean = sum_l / n;
                    variance[pixel] = std::max(0.0, sum_l2 / n - mean * mean) / n;
                    if (2 * on_surface > samples_per_pixel && seen.normal.length_squared() > 1e-12)
                        guides[pixel] = {true, seen.albedo / on_surface, unit_vector(seen.normal),
                                         seen.position / on_surface, seen.depth / on_surface};
                }
            }
            const int done = rows_done.fetch_add(1) + 1;
            if (done * 20 / height != (done - 1) * 20 / height) {
                const std::lock_guard<std::mutex> lock(progress_mutex);
                std::clog << '\r' << done * 100 / height << " %" << std::flush;
            }
        }
    };
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < thread_count; ++t) threads.emplace_back(worker);
    for (auto& t : threads) t.join();

    // From light to picture: exposure, lens glow, film response.
    if (denoise_strength > 0) denoise(image, width, height, guides, std::move(variance), denoise_strength, denoise_passes);
    for (Color& c : image) c *= exposure;
    {
        std::vector<Color> rays;  // measured before the glow is added, so that it does not grow rays too
        if (glare > 0) rays = glare_layer(image, width, height, glare_rays, glare_size, glare_angle);
        if (bloom > 0) add_bloom(image, width, height, bloom, bloom_size);
        for (std::size_t i = 0; i < rays.size(); ++i) image[i] += glare * rays[i];
    }
    if (hdr > 0 || saturation != 1.0) hdr_look(image, width, height, hdr, hdr > 0 ? hdr_detail : 0.0, hdr_size, saturation);
    // Defects of the lens and of the film.
    if (aberration > 0) chromatic_aberration(image, width, height, aberration);
    if (vignette_amount > 0) vignette(image, width, height, vignette_amount);
    if (tone == "film") {
        for (Color& c : image) c = {filmic(c.x), filmic(c.y), filmic(c.z)};
    }
    if (grain > 0) film_grain(image, width, height, grain);

    // Binary PPM (P6).
    std::ofstream out(output, std::ios::binary);
    if (!out) {
        std::cerr << "\rCannot open " << output << " for writing\n";
        return 1;
    }
    out << "P6\n" << width << ' ' << height << "\n255\n";
    for (const Color& c : image) {
        const unsigned char rgb[3] = {to_byte(c.x), to_byte(c.y), to_byte(c.z)};
        out.write(reinterpret_cast<const char*>(rgb), 3);
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::clog << "\rDone in " << std::lround(seconds) << " s. Image written to " << output << '\n';
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        return render(argc, argv);
    } catch (const ConfigError& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
