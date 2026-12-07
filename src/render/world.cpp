#include "render/world.h"

#include <string>
#include <cmath>
#include <optional>
#include <vector>

#include "core/color.h"
#include "core/math.h"
#include "core/sampling.h"
#include "geometry/objects.h"
#include "scene/config.h"
#include "scene/scene_loader.h"

std::optional<Hit> closest_hit(const World& world, const Ray& r) {
    return closest_hit(world.objects, r, world.settings.epsilon);
}

Color visibility(const World& world, const Point3& from, const Vec3& towards_light, double time,
                 double distance) {
    return transmittance(world.objects, Ray{from, towards_light, time}, world.settings.epsilon, distance);
}

Color sky_color(const World& world, const Vec3& dir, bool with_sun) {
    Color c = world.sky.at(dir);
    if (with_sun) {
        const double facing = dot(dir, world.sun.direction);
        if (facing > 0) c += (world.sun.glow * std::pow(facing, world.sun.size)) * world.sun.color;
    }
    return c;
}

TraceSettings TraceSettings::read(const Config& config) {
    TraceSettings t;
    const Section& render = config.get("render");
    t.max_depth = render.integer("max_depth");
    if (t.max_depth < 1 || t.max_depth > kMaxTraceDepth)
        render.fail("max_depth", "must be between 1 and " + std::to_string(kMaxTraceDepth));
    t.epsilon = render.number("epsilon");
    t.min_contribution = render.number("min_contribution", 0.01);
    const Section& lighting = config.get("lighting");
    t.bounces = lighting.integer("bounces", 2);
    t.bounce_limit = lighting.number("bounce_limit", 4.0);
    t.lamp_rays = lighting.integer("lamp_rays", 0);
    if (t.lamp_rays < 0) lighting.fail("lamp_rays", "must be 0 (every lamp) or more");
    return t;
}

World build_world(const Config& config, std::size_t& triangles) {
    World world;
    world.settings = TraceSettings::read(config);
    {
        const Section& s = config.get("sky");
        world.sky = Sky(s, config.shared_library());
        world.sun.direction = unit_vector(s.vec3("sun_direction"));
        make_basis(world.sun.direction, world.sun.u, world.sun.v);
        world.sun.color = s.vec3("sun_color");
        world.sun.glow = s.number("sun_glow");
        world.sun.size = s.number("sun_size");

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
        world.sun.light = s.number("sun") * world.sun.color;
        world.sun.radius = std::tan(s.number("sun_softness", 0.3) * kPi / 180.0);
    }
    world.lamps = load_lamps(config);
    world.fog = load_fog(config, world.fill);

    BuiltScene built = build_scene(config);
    triangles = built.triangles;
    world.objects = std::move(built.shapes);
    return world;
}
