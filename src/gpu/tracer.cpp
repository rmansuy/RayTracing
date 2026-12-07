#include "gpu/tracer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "gpu/single.h"
#include "render/world.h"

namespace gpu {

namespace {

constexpr float kPi = 3.14159265358979323846f;

// A ray's place in the chain of rays that started at the camera (see Path).
struct Place {
    std::uint32_t depth = 0, bounces = 0;
    float weight = 1;
};

// A ray to follow from a surface, and what becomes of the light it finds (see Branch).
struct Branch {
    Ray ray{};
    Place place;
    F3 weight{1, 1, 1};
    float limit = kFar;
};

// What a surface sends back: light known at once and at most two rays to follow.
struct Scatter {
    F3 light{0, 0, 0};
    int count = 0;
    Branch branches[2];

    void add(const Branch& branch, bool wanted) {
        if (wanted) branches[count++] = branch;
    }
    void scale(const F3& k) {
        light = k * light;
        for (int i = 0; i < count; ++i) branches[i].weight = k * branches[i].weight;
    }
};

// One hit to shade (see Surface).
struct Spot {
    const Tables& tables;
    const Ray& ray;
    const SurfaceHit& hit;
    const Material& m;
    Place place;
    F3 dir, n, above, below, local;
    float cos_theta;
    bool sharp;
};

Ray ray_from(const F3& origin, const F3& direction, float time) {
    Ray ray{};
    store(ray.origin, origin);
    store(ray.direction, direction);
    ray.time = time;
    return ray;
}

F3 reflect(const F3& v, const F3& n) { return v - (2 * dot(v, n)) * n; }

F3 refract(const F3& uv, const F3& n, float eta_ratio) {
    const float cos_theta = std::min(dot(-uv, n), 1.0f);
    const F3 perp = eta_ratio * (uv + cos_theta * n);
    return perp + (-std::sqrt(std::fabs(1.0f - dot(perp, perp)))) * n;
}

// Schlick's approximation: share of light reflected by glass at a given angle.
float reflectance(float cosine, float eta_ratio) {
    float r0 = (1 - eta_ratio) / (1 + eta_ratio);
    r0 = r0 * r0;
    return r0 + (1 - r0) * std::pow(1 - cosine, 5.0f);
}

void make_basis(const F3& n, F3& a, F3& b) {
    a = unit(cross(std::fabs(n.x) > 0.9f ? F3{0, 1, 0} : F3{1, 0, 0}, n));
    b = cross(n, a);
}

void random_in_disc(Rng& rng, float& x, float& y) {
    do {
        x = 2 * random_float(rng) - 1;
        y = 2 * random_float(rng) - 1;
    } while (x * x + y * y >= 1);
}

F3 random_in_ball(Rng& rng) {
    for (;;) {
        const float x = 2 * random_float(rng) - 1, y = 2 * random_float(rng) - 1, z = 2 * random_float(rng) - 1;
        const F3 p{x, y, z};
        if (dot(p, p) < 1) return p;
    }
}

F3 random_matte_direction(const F3& n, Rng& rng) {
    F3 a{0, 0, 0}, b{0, 0, 0};
    make_basis(n, a, b);
    const float r = std::sqrt(random_float(rng));
    const float angle = 2 * kPi * random_float(rng);
    return (r * std::cos(angle)) * a + (r * std::sin(angle)) * b + std::sqrt(std::max(0.0f, 1 - r * r)) * n;
}

F3 limited(const F3& c, float limit) { return {std::min(c.x, limit), std::min(c.y, limit), std::min(c.z, limit)}; }

// Light let through from `from` towards a light (unit vector), up to `distance`.
F3 visibility(const Tables& tables, const F3& from, const F3& towards, float time, float distance) {
    float through[3];
    transmittance(tables, ray_from(from, towards, time), tables.lighting.epsilon, distance, through);
    return F3(through);
}

// ---- Fog (see Fog) ----

float fog_density_at(const Lighting& l, float y) {
    return l.fog_height > 0 ? l.fog_density * std::exp(-(y - l.fog_base) / l.fog_height) : l.fog_density;
}
float fog_optical_depth(const Lighting& l, const F3& o, const F3& d, float distance) {
    distance = std::min(distance, l.fog_range);
    if (l.fog_height <= 0) return l.fog_density * distance;
    const float k = d.y / l.fog_height;
    const float start = fog_density_at(l, o.y);
    if (std::fabs(k * distance) < 1e-6f) return start * distance;
    // Written as the difference of the densities at both ends: in single precision,
    // start * (1 - exp(-k * distance)) would be 0 * infinity for a ray coming down from far above.
    return (start - fog_density_at(l, o.y + d.y * distance)) / k;
}
float fog_transmittance(const Lighting& l, const F3& o, const F3& d, float distance) {
    return l.fog_on != 0 ? std::exp(-fog_optical_depth(l, o, d, distance)) : 1.0f;
}
// Henyey-Greenstein: share of the light scattered by an angle whose cosine is c.
float fog_phase(const Lighting& l, float c) {
    const float g = l.fog_anisotropy, denom = 1 + g * g - 2 * g * c;
    return (1 - g * g) / (4 * kPi * denom * std::sqrt(denom));
}

// Share of the lamp's light sent in the direction `out` (as Lamp::beam).
float beam(const Lamp& lamp, const F3& out) {
    float share = 1;
    if (lamp.spot != 0) {
        const float c = dot(out, F3(lamp.direction));
        if (c <= lamp.cos_outer) return 0;
        if (c < lamp.cos_inner) {
            const float s = (c - lamp.cos_outer) / (lamp.cos_inner - lamp.cos_outer);
            share = s * s * (3 - 2 * s);
        }
    }
    if (lamp.cut != 0) {
        if (out.y >= lamp.cut_high) return 0;
        if (out.y > lamp.cut_low) {
            const float s = (lamp.cut_high - out.y) / (lamp.cut_high - lamp.cut_low);
            share *= s * s * (3 - 2 * s);
        }
    }
    return share;
}

// ---- Sky (see Sky, sky_color) ----

F3 sky_photo(const Tables& tables, const F3& d) {
    const Tracing& t = tables.tracing;
    const auto width = static_cast<int>(t.sky_width), height = static_cast<int>(t.sky_height);
    const float turn = (std::atan2(d.z, d.x) - t.sky_rotation) / (2 * kPi);
    const float fx = (turn - std::floor(turn)) * static_cast<float>(width) - 0.5f;
    const float fy = (0.5f - std::asin(std::min(std::max(d.y, -1.0f), 1.0f)) / kPi) * static_cast<float>(height) - 0.5f;
    const int x0 = static_cast<int>(std::floor(fx)), y0 = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
    F3 c{0, 0, 0};
    for (int j = 0; j < 2; ++j) {
        const int y = std::clamp(y0 + j, 0, height - 1);
        for (int i = 0; i < 2; ++i) {
            const int x = ((x0 + i) % width + width) % width;
            const float* p = tables.pixels.data() + t.sky_first + (static_cast<std::size_t>(y) * t.sky_width + static_cast<std::size_t>(x)) * 3;
            c = c + ((i ? tx : 1 - tx) * (j ? ty : 1 - ty)) * F3(p);
        }
    }
    return limited(t.sky_strength * c, t.sky_limit);
}

F3 sky_color(const Tables& tables, const F3& dir, bool with_sun) {
    const Tracing& t = tables.tracing;
    F3 c{0, 0, 0};
    if (t.sky_program == kNothing) {
        c = sky_photo(tables, dir);
    } else {
        const float at[3] = {dir.x, dir.y, dir.z};
        float rgb[3];
        formula_at(tables, t.sky_program, at, rgb);
        c = {std::max(0.0f, rgb[0]), std::max(0.0f, rgb[1]), std::max(0.0f, rgb[2])};
    }
    if (with_sun) {
        const float facing = dot(dir, F3(tables.lighting.sun_direction));
        if (facing > 0) c = c + (t.sun_glow * std::pow(facing, t.sun_size)) * F3(t.sun_color);
    }
    return c;
}

// ---- Materials (see render/materials.cpp) ----

// Color of the material at the point p of the object at rest (as Material::color_at).
F3 color_at(const Tables& tables, const Material& m, const F3& p) {
    const float at[3] = {p.x, p.y, p.z};
    float values[3];
    F3 c(m.albedo);
    if (m.texture != kNothing) {
        formula_at(tables, m.texture, at, values);
        c = values[0] * c;
    }
    if (m.photo != kNothing) {
        formula_at(tables, m.photo_at, at, values);
        float rgb[3];
        picture_color(tables, m.photo, values[0], values[1], rgb);
        c = c * F3(rgb);
    }
    return c;
}

// Direction of the metal flake found at the point p (one flake per small cube of space).
F3 flake_normal(const Material& m, const F3& p, const F3& n) {
    const auto ix = static_cast<std::int32_t>(std::floor(p.x / m.flake_size));
    const auto iy = static_cast<std::int32_t>(std::floor(p.y / m.flake_size));
    const auto iz = static_cast<std::int32_t>(std::floor(p.z / m.flake_size));
    auto random = [&](std::int32_t salt) {
        return static_cast<float>(lattice(ix + salt, iy - salt, iz ^ salt)) * (2.0f / 4294967295.0f) - 1.0f;
    };
    return unit(n + m.flake_spread * F3{random(101), random(2003), random(30011)});
}

// Share of the facets of a rough surface (GGX) not hidden by others (Smith).
float facets_visible(float width2, float c) { return 2 * c / (c + std::sqrt(width2 + (1 - width2) * c * c)); }

// One more ray, if it can still change the pixel noticeably (as Surface::follow).
bool follow(const Spot& s, const F3& origin, const F3& direction, float share, Branch& branch) {
    const Tracing& t = s.tables.tracing;
    if (s.place.depth + 1 >= t.max_depth || s.place.weight * share < t.min_contribution) return false;
    branch = Branch{};
    branch.ray = ray_from(origin, direction, s.ray.time);
    branch.place = {s.place.depth + 1, s.place.bounces, s.place.weight * share};
    return true;
}

// Mirror-like bounce, blurred by the roughness (as Surface::mirror).
bool mirror(const Spot& s, float roughness, float share, Rng& rng, Branch& branch) {
    const F3& n = s.n;
    if (roughness <= 0) {
        const F3 reflected = reflect(s.dir, n);
        if (dot(reflected, n) <= 0) return false;
        return follow(s, s.above, reflected, share, branch);
    }
    const float width = roughness * roughness, width2 = width * width;
    const float u1 = random_float(rng);
    const float u2 = random_float(rng);
    const float cos_tilt = std::sqrt((1 - u1) / (1 + (width2 - 1) * u1));
    const float sin_tilt = std::sqrt(std::max(0.0f, 1 - cos_tilt * cos_tilt));
    F3 tangent{0, 0, 0}, bitangent{0, 0, 0};
    make_basis(n, tangent, bitangent);
    const F3 facet = (sin_tilt * std::cos(2 * kPi * u2)) * tangent + (sin_tilt * std::sin(2 * kPi * u2)) * bitangent + cos_tilt * n;
    const float towards_eye = dot(-s.dir, facet);
    if (towards_eye <= 0) return false;
    const F3 reflected = reflect(s.dir, facet);
    const float out = dot(reflected, n), in = dot(-s.dir, n);
    if (out <= 0 || in <= 0) return false;
    const float weight =
        std::min(2.0f, facets_visible(width2, in) * facets_visible(width2, out) * towards_eye / (in * cos_tilt));
    if (!follow(s, s.above, reflected, share * weight, branch)) return false;
    branch.weight = {weight, weight, weight};
    branch.limit = s.tables.tracing.bounce_limit;
    return true;
}

// What a surface makes of the light of the sun and of the lamps (as each_light with
// the two things the engine does with it). `gloss` < 0: a matte surface (shade_diffuse);
// otherwise the glints of a glossy surface of that width (direct_gloss).
struct Received {
    F3 light{0, 0, 0}, highlight{0, 0, 0};
};

void receive(const Spot& s, float width2, const F3& towards, float facing, const F3& in, Received& r) {
    if (width2 >= 0) {
        const float seen = dot(-s.dir, s.n);
        const float tilt = dot(s.n, unit(towards - s.dir));
        const float spread = tilt * tilt * (width2 - 1) + 1;
        const float facets = width2 / (kPi * spread * spread);
        r.light = r.light + (facets * facets_visible(width2, seen) * facets_visible(width2, facing) / (4 * seen)) * in;
        return;
    }
    const Material& m = s.m;
    r.light = r.light + facing * in;
    const F3 halfway = unit(towards - s.dir);
    if (m.specular > 0)
        r.highlight = r.highlight + (m.specular * std::pow(std::max(0.0f, dot(s.n, halfway)), m.specular_power)) * in;
    if (m.flakes > 0) {
        const float aligned = std::max(0.0f, dot(flake_normal(m, s.local, s.n), halfway));
        r.highlight = r.highlight + (m.flakes * std::pow(aligned, m.flake_power)) * (F3(m.flake_color) * in);
    }
}

// How much of the light coming from `towards` the surface sends back (as the `weigh`
// functions of the engine); `gain` is the brightest color of a matte surface.
float weigh(const Spot& s, float gain, float width2, const F3& towards, float facing) {
    if (width2 >= 0) {
        const float seen = dot(-s.dir, s.n);
        const float tilt = dot(s.n, unit(towards - s.dir));
        const float spread = tilt * tilt * (width2 - 1) + 1;
        const float facets = width2 / (kPi * spread * spread);
        return facets * facets_visible(width2, seen) * facets_visible(width2, facing) / (4 * seen);
    }
    const Material& m = s.m;
    const F3 halfway = unit(towards - s.dir);
    float sent = facing * gain;
    if (m.specular > 0) sent += m.specular * std::pow(std::max(0.0f, dot(s.n, halfway)), m.specular_power);
    if (m.flakes > 0) {
        const float aligned = std::max(0.0f, dot(flake_normal(m, s.local, s.n), halfway));
        sent += m.flakes * std::pow(aligned, m.flake_power) * brightest(F3(m.flake_color));
    }
    return sent;
}

// A random point of a lamp seen from the surface (as Aim).
struct Aim {
    F3 towards;
    float facing = 0, distance = 0, share = 0;
    bool lit = false;
};

Aim aim(const Spot& s, const Lamp& lamp, float gain, const F3& ball) {
    Aim a;
    const F3 to_lamp = F3(lamp.position) + s.ray.time * F3(lamp.shift) + lamp.radius * ball - s.above;
    a.distance = std::sqrt(dot(to_lamp, to_lamp));
    if (a.distance < 1e-6f) return a;
    a.towards = (1 / a.distance) * to_lamp;
    a.facing = dot(s.n, a.towards);
    if (a.facing <= 0) return a;
    a.share = beam(lamp, -a.towards) / std::max(a.distance * a.distance, lamp.radius * lamp.radius);
    if (a.share <= 0) return a;
    // Lamps too far or too weak to matter here are not tested for shadows.
    a.lit = a.facing * a.share * brightest(F3(lamp.power)) * gain >= 1e-4f;
    return a;
}

Received each_light(const Spot& s, float gain, float width2, Rng& rng) {
    const Tables& tables = s.tables;
    const Lighting& l = tables.lighting;
    const F3& n = s.n;
    const F3& origin = s.above;
    const float time = s.ray.time;
    Received r;

    const F3 sun_direction(l.sun_direction), sun_light(l.sun_light);
    const float facing_sun = dot(n, sun_direction);
    if (facing_sun > 0 && brightest(sun_light) > 0) {
        float dx, dy;
        random_in_disc(rng, dx, dy);
        const F3 towards_sun = unit(sun_direction + l.sun_radius * (dx * F3(l.sun_u) + dy * F3(l.sun_v)));
        const F3 sun = (fog_transmittance(l, origin, towards_sun, kFar) * sun_light) *
                       visibility(tables, origin, towards_sun, time, kFar);
        if (brightest(sun) > 0) receive(s, width2, sun_direction, facing_sun, sun, r);
    }
    // With more lamps than lamp_rays, they get their shadow ray by chance (as each_light).
    const std::uint32_t rays = tables.tracing.lamp_rays;
    const bool choose = rays > 0 && l.lamp_count > rays;
    // One random point of the unit ball serves all the lamps.
    F3 ball{0, 0, 0};
    if (l.lamp_count > 0) ball = random_in_ball(rng);
    float total = 0;
    if (choose) {
        for (std::uint32_t k = 0; k < l.lamp_count; ++k) {
            const Lamp& lamp = tables.lamps[k];
            const Aim a = aim(s, lamp, gain, ball);
            if (a.lit) total += weigh(s, gain, width2, a.towards, a.facing) * a.share * brightest(F3(lamp.power));
        }
    }
    for (std::uint32_t k = 0; k < l.lamp_count; ++k) {
        const Lamp& lamp = tables.lamps[k];
        const Aim a = aim(s, lamp, gain, ball);
        if (!a.lit) continue;
        const F3 power(lamp.power);
        float share = a.share;
        if (choose) {
            const float chance =
                std::min(1.0f, static_cast<float>(rays) * weigh(s, gain, width2, a.towards, a.facing) * share * brightest(power) / total);
            if (!(chance > 0)) continue;
            if (chance < 1) {
                if (random_float(rng) >= chance) continue;
                share /= chance;
            }
        }
        share *= fog_transmittance(l, origin, a.towards, a.distance);
        const F3 in = (share * power) * visibility(tables, origin, a.towards, time, a.distance - lamp.radius);
        if (brightest(in) > 0) receive(s, width2, a.towards, a.facing, in, r);
    }
    return r;
}

// Glints of the sun and of the lamps on a rough glossy surface (as direct_gloss).
F3 direct_gloss(const Spot& s, float roughness, Rng& rng) {
    if (dot(-s.dir, s.n) <= 0) return {0, 0, 0};
    const float width = std::max(0.02f, roughness * roughness), width2 = width * width;
    return each_light(s, 1 / (kPi * width2), width2, rng).light;
}

Scatter shade_diffuse(const Spot& s, Rng& rng) {
    const Tracing& t = s.tables.tracing;
    const F3 albedo = color_at(s.tables, s.m, s.local);
    const Received r = each_light(s, brightest(albedo), -1, rng);
    F3 light = r.light;

    Scatter out;
    const float weight = s.place.weight * brightest(albedo);
    if (s.place.bounces < t.bounces && s.place.depth + 1 < t.max_depth && weight >= t.min_contribution) {
        Branch branch;
        branch.ray = ray_from(s.above, random_matte_direction(s.n, rng), s.ray.time);
        branch.place = {s.place.depth + 1, s.place.bounces + 1, weight};
        branch.weight = albedo;
        branch.limit = t.bounce_limit;
        out.add(branch, true);
    } else {
        light = light + F3(t.fill);
    }
    out.light = albedo * light + r.highlight;
    return out;
}

Scatter shade_paint(const Spot& s, Rng& rng) {
    const Material& m = s.m;
    const float kr = m.shine + m.fresnel * (1.0f - m.shine) * std::pow(1.0f - s.cos_theta, 5.0f);
    Scatter out = shade_diffuse(s, rng);
    out.scale((1.0f - kr) * F3{1, 1, 1});
    if (s.sharp) {
        Branch reflection;
        if (mirror(s, m.roughness, kr, rng, reflection)) {
            reflection.weight = F3{kr, kr, kr} * reflection.weight;
            out.add(reflection, true);
        }
        if (m.roughness > 0) out.light = out.light + kr * direct_gloss(s, m.roughness, rng);
    }
    return out;
}

Scatter shade_metal(const Spot& s, Rng& rng) {
    const Material& m = s.m;
    const F3 tint = color_at(s.tables, m, s.local);
    Scatter out;
    Branch reflection;
    out.add(reflection, mirror(s, m.roughness, brightest(tint), rng, reflection));
    if (s.sharp && m.roughness > 0) out.light = direct_gloss(s, m.roughness, rng);
    out.scale(tint);
    return out;
}

Scatter shade_thin_glass(const Spot& s, Rng& rng) {
    const Material& m = s.m;
    const F3 albedo(m.albedo);
    const float kr = reflectance(s.cos_theta, 1.0f / m.ior);
    Scatter out;
    Branch through;
    out.add(through, follow(s, s.below, s.dir, (1.0f - kr) * brightest(albedo), through));
    out.scale((1.0f - kr) * albedo);
    if (s.sharp) {
        Branch reflection;
        if (mirror(s, 0.0f, kr, rng, reflection)) {
            reflection.weight = {kr, kr, kr};
            out.add(reflection, true);
        }
    }
    return out;
}

Scatter shade_glass(const Spot& s, Rng& rng) {
    const Material& m = s.m;
    const F3 albedo(m.albedo);
    const float eta_ratio = s.hit.front != 0 ? 1.0f / m.ior : m.ior;
    const float sin_theta = std::sqrt(1.0f - s.cos_theta * s.cos_theta);
    const float tint = brightest(albedo);
    Scatter out;
    if (eta_ratio * sin_theta > 1.0f) {  // total internal reflection
        Branch reflection;
        out.add(reflection, mirror(s, 0.0f, tint, rng, reflection));
        out.scale(albedo);
        return out;
    }
    const float kr = reflectance(s.cos_theta, eta_ratio);
    Branch through;
    out.add(through, follow(s, s.below, refract(s.dir, s.n, eta_ratio), (1.0f - kr) * tint, through));
    out.scale((1.0f - kr) * F3{1, 1, 1});
    if (s.sharp) {
        Branch reflection;
        if (mirror(s, 0.0f, kr * tint, rng, reflection)) {
            reflection.weight = {kr, kr, kr};
            out.add(reflection, true);
        }
    }
    out.scale(albedo);
    return out;
}

// What the ray hits, without the fog (as trace_clear); `distance` receives how far.
Scatter trace_clear(const Tables& tables, const Ray& ray, const Place& place, Rng& rng, float& distance, bool& met,
                    Seen* seen) {
    const F3 direction(ray.direction);
    const F3 dir = unit(direction);
    const bool sharp = place.bounces == 0;
    const float epsilon = tables.lighting.epsilon;

    const SurfaceHit hit = surface_hit(tables, ray, epsilon);
    met = hit.triangle != kNothing;
    if (!met) {
        distance = kFar;
        Scatter sky;
        sky.light = sky_color(tables, dir, sharp);
        return sky;
    }
    distance = hit.t * std::sqrt(dot(direction, direction));

    const Material& m = tables.materials[hit.material];
    const F3 n(hit.normal), point(hit.point);
    if (seen && m.type != kLight) {
        store(seen->albedo, color_at(tables, m, F3(hit.local)));
        seen->surface = 1;
        store(seen->normal, n);
        seen->depth = distance;
        store(seen->position, point);
    }
    const Spot spot{tables, ray,  hit, m, place, dir, n, point + epsilon * n, point - epsilon * n, F3(hit.local),
                    std::min(std::max(dot(-dir, n), 0.0f), 1.0f), sharp};
    switch (m.type) {
        case kDiffuse: return shade_diffuse(spot, rng);
        case kPaint: return shade_paint(spot, rng);
        case kMetal: return shade_metal(spot, rng);
        case kThinGlass: return shade_thin_glass(spot, rng);
        case kGlass: return shade_glass(spot, rng);
        default: break;
    }
    Scatter glow;
    glow.light = F3(m.albedo);
    return glow;
}

// Light scattered towards the ray's origin by the fog over its first `distance` meters
// (as fog_glow).
// A point of the fog chosen near a lamp (as FogAim).
struct FogAim {
    F3 p, towards;
    float d = 0, share = 0;
    bool lit = false;
};

FogAim aim_fog(const Tables& tables, const Lamp& lamp, const Ray& ray, const F3& dir, float length, float where) {
    const Lighting& l = tables.lighting;
    const F3 origin(ray.origin);
    FogAim a;
    const F3 center = F3(lamp.position) + ray.time * F3(lamp.shift);
    const float along = dot(center - origin, dir);
    const F3 off = origin + along * dir - center;
    const float away = std::max(std::sqrt(dot(off, off)), lamp.radius);
    const float a0 = std::atan2(-along, away), a1 = std::atan2(length - along, away);
    if (a1 - a0 < 1e-9f) return a;
    const float t = along + away * std::tan(a0 + (a1 - a0) * where);
    a.p = origin + t * dir;
    const F3 to_lamp = center - a.p;
    a.d = std::sqrt(dot(to_lamp, to_lamp));
    if (a.d < 1e-6f) return a;
    a.towards = (1 / a.d) * to_lamp;
    a.share = beam(lamp, -a.towards);
    if (a.share <= 0) return a;
    a.share *= fog_density_at(l, a.p.y) * fog_phase(l, dot(-a.towards, dir)) * (a1 - a0) / away *
               std::exp(-fog_optical_depth(l, origin, dir, t) - fog_optical_depth(l, a.p, a.towards, a.d));
    a.lit = a.share * brightest(F3(lamp.power)) >= 1e-5f;
    return a;
}

F3 fog_glow(const Tables& tables, const Ray& ray, const F3& dir, float distance, bool with_lights, Rng& rng) {
    const Lighting& l = tables.lighting;
    const F3 origin(ray.origin), fog_color(l.fog_color);
    const float length = std::min(distance, l.fog_range);
    if (length <= 0) return {0, 0, 0};
    const float transmitted = std::exp(-fog_optical_depth(l, origin, dir, length));
    F3 glow = (1 - transmitted) * (fog_color * F3(l.fog_ambient));
    if (!with_lights) return glow;

    const std::uint32_t rays = tables.tracing.lamp_rays;
    const bool choose = rays > 0 && l.lamp_count > rays;
    // One random number places the point of every lamp.
    const float where = l.lamp_count > 0 ? random_float(rng) : 0.0f;
    float total = 0;
    if (choose) {
        for (std::uint32_t k = 0; k < l.lamp_count; ++k) {
            const FogAim a = aim_fog(tables, tables.lamps[k], ray, dir, length, where);
            if (a.lit) total += a.share * brightest(F3(tables.lamps[k].power));
        }
    }
    for (std::uint32_t k = 0; k < l.lamp_count; ++k) {
        const Lamp& lamp = tables.lamps[k];
        const FogAim a = aim_fog(tables, lamp, ray, dir, length, where);
        if (!a.lit) continue;
        const F3 power(lamp.power);
        float share = a.share;
        if (choose) {
            const float chance = std::min(1.0f, static_cast<float>(rays) * share * brightest(power) / total);
            if (!(chance > 0)) continue;
            if (chance < 1) {
                if (random_float(rng) >= chance) continue;
                share /= chance;
            }
        }
        glow = glow + (share * (fog_color * power)) * visibility(tables, a.p, a.towards, ray.time, a.d - lamp.radius);
    }

    const F3 sun_direction(l.sun_direction), sun_light(l.sun_light);
    if (brightest(sun_light) > 0) {
        const float t = length * random_float(rng);
        const F3 p = origin + t * dir;
        const float share = fog_density_at(l, p.y) * fog_phase(l, dot(sun_direction, dir)) * length *
                            std::exp(-fog_optical_depth(l, origin, dir, t) - fog_optical_depth(l, p, sun_direction, kFar));
        if (share > 1e-6f) glow = glow + (share * (fog_color * sun_light)) * visibility(tables, p, sun_direction, ray.time, kFar);
    }
    return glow;
}

}  // namespace

Light trace(const Tables& tables, const Ray& first_ray, Rng& rng, Seen* seen) {
    if (seen) *seen = Seen{};
    // The tree of rays, walked without any function calling itself (as trace of the engine).
    struct Waiting {
        Ray ray;
        Place place;
        F3 weight;
        float limit;
    };
    struct Open {
        F3 light;
        float through;
        F3 glow;
        F3 weight;
        float limit;
        int missing;
    };
    Waiting waiting[kMaxTraceDepth + 2];
    Open open[kMaxTraceDepth + 1];
    int waiting_count = 0, open_count = 0;
    waiting[waiting_count++] = {first_ray, Place{}, F3{1, 1, 1}, kFar};
    Light result{{0, 0, 0}, 0};

    for (;;) {
        const Waiting next = waiting[--waiting_count];
        float distance = 0;
        bool met = false;
        const Scatter surface = trace_clear(tables, next.ray, next.place, rng, distance, met, open_count == 0 ? seen : nullptr);
        if (open_count == 0 && met) result.met = 1;
        float through = 1;
        F3 glow{0, 0, 0};
        if (tables.lighting.fog_on != 0) {
            const F3 dir = unit(F3(next.ray.direction));
            through = std::exp(-fog_optical_depth(tables.lighting, F3(next.ray.origin), dir, distance));
            glow = fog_glow(tables, next.ray, dir, distance, next.place.bounces == 0, rng);
        }
        open[open_count++] = {surface.light, through, glow, next.weight, next.limit, surface.count};
        // Last branch on top: the first one is traced first, with everything that follows from it.
        for (int i = surface.count - 1; i >= 0; --i) {
            const Branch& b = surface.branches[i];
            waiting[waiting_count++] = {b.ray, b.place, b.weight, b.limit};
        }
        // Rays with nothing left to wait for hand their light to their parent.
        while (open[open_count - 1].missing == 0) {
            const Open done = open[--open_count];
            const F3 light = done.through * done.light + done.glow;
            if (open_count == 0) {
                store(result.color, light);
                return result;
            }
            Open& parent = open[open_count - 1];
            parent.light = parent.light + done.weight * limited(light, done.limit);
            --parent.missing;
        }
    }
}

void add_sample(Sums& sums, const Light& light, const Seen& seen) {
    const float* c = light.color;
    if (!(std::fabs(c[0] + c[1] + c[2]) <= 3.0e38f)) return;  // not a number, or endless
    const float l = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
    sums.brightness += l;
    sums.brightness2 += l * l;
    for (int k = 0; k < 3; ++k) sums.light[k] += c[k];
    if (seen.surface == 0) return;
    sums.on_surface += 1;
    sums.depth += seen.depth;
    for (int k = 0; k < 3; ++k) {
        sums.albedo[k] += seen.albedo[k];
        sums.normal[k] += seen.normal[k];
        sums.position[k] += seen.position[k];
    }
}

RenderResult to_picture(const std::vector<Sums>& sums, int width, int height, int samples) {
    RenderResult out;
    out.image = Image(width, height);
    out.guides = PixelGrid<Guide>(width, height);
    out.variance = PixelGrid<double>(width, height);
    const double n = samples;
    for (std::size_t p = 0; p < sums.size(); ++p) {
        const Sums& s = sums[p];
        out.image[p] = Color{s.light[0], s.light[1], s.light[2]} / n;
        const double mean = s.brightness / n;
        out.variance[p] = std::max(0.0, s.brightness2 / n - mean * mean) / n;
        const Vec3 normal{s.normal[0], s.normal[1], s.normal[2]};
        const double on_surface = s.on_surface;
        if (2 * on_surface > n && normal.length_squared() > 1e-12)
            out.guides[p] = {true, Color{s.albedo[0], s.albedo[1], s.albedo[2]} / on_surface, unit_vector(normal),
                             Point3{s.position[0], s.position[1], s.position[2]} / on_surface, s.depth / on_surface};
    }
    return out;
}

}  // namespace gpu
