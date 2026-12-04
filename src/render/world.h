#pragma once

// The scene as the renderer sees it (World), and the queries every ray needs.

#include <cmath>
#include <optional>
#include <vector>

#include "core/color.h"
#include "core/math.h"
#include "core/sampling.h"
#include "geometry/shapes.h"
#include "render/fog.h"
#include "render/lights.h"
#include "render/sky.h"
#include "scene/config.h"
#include "scene/scene_loader.h"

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

inline std::optional<Hit> closest_hit(const World& world, const Ray& r) {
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
inline Color visibility(const World& world, const Point3& from, const Vec3& towards_light, double time,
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
inline Color sky_color(const World& world, const Vec3& dir, bool with_sun) {
    Color c = world.sky.at(dir);
    if (with_sun) {
        const double facing = dot(dir, world.sun_dir);
        if (facing > 0) c += (world.sun_glow * std::pow(facing, world.sun_size)) * world.sun_color;
    }
    return c;
}

// Everything but the camera, from the scene file: render limits, sky, sun, lamps, fog
// and objects. `triangles` receives the number of triangles of the objects.
inline World build_world(const Config& config, std::size_t& triangles) {
    World world;
    const Section& render_cfg = config.get("render");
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
    world.fog = load_fog(config, world.fill);

    BuiltScene built = build_scene(config);
    triangles = built.triangles;
    world.objects = std::move(built.shapes);
    return world;
}
