#pragma once

// The scene as the renderer sees it (World), and the queries every ray needs.

#include <optional>
#include <vector>

#include "core/math.h"
#include "geometry/objects.h"
#include "render/fog.h"
#include "render/lights.h"
#include "render/sky.h"
#include "scene/config.h"

// Longest chain of rays the tracer has room for (see max_depth).
inline constexpr int kMaxTraceDepth = 64;

// Limits of the path tracing, from the [render] and [lighting] sections.
struct TraceSettings {
    int max_depth = 10;             // longest chain of rays (reflections, panes of glass, bounces)
    double epsilon = 0.001;         // avoids a ray re-hitting the surface it starts on
    double min_contribution = 0.01; // rays that would change the pixel by less than this are not traced
    int bounces = 2;                // how many times the light of the sky is followed from matte surface to matte surface
    double bounce_limit = 4;        // brightest light a bounce can bring (avoids isolated white dots)
    int lamp_rays = 0;              // shadow rays sent to the lamps from a point, on average (0: one to every lamp)

    static TraceSettings read(const Config& config);
};

// The sun, from the [sky] and [lighting] sections.
struct Sun {
    Vec3 direction{0, 1, 0};  // unit vector towards the sun
    Vec3 u, v;                // unit vectors across the sun's disc
    double radius = 0;        // size of the disc (tangent of its angular radius): softness of the shadows
    Color light{0, 0, 0};     // light received from the sun by a surface facing it
    Color color{1, 1, 1};     // sun as seen in reflections...
    double glow = 0, size = 1000;
};

// Everything the renderer needs besides the camera.
struct World {
    TraceSettings settings;
    Scene objects;
    Sky sky;
    Sun sun;
    Color fill;  // light assumed to come from everywhere once the bounces are used up
    std::vector<Lamp> lamps;
    Fog fog;
};

// A ray's place in the chain of rays that started at the camera.
struct Path {
    int depth = 0;      // rays already traced before this one
    int bounces = 0;    // of which bounces on matte surfaces
    double weight = 1;  // share of the pixel's color this ray can still account for
};

std::optional<Hit> closest_hit(const World& world, const Ray& r);

// Share of the sunlight (per color) that reaches the point: 0 in the shadow, tinted behind glass.
Color visibility(const World& world, const Point3& from, const Vec3& towards_light, double time,
                 double distance = kInfinity);

// The sun itself is only shown to the rays that come straight from the camera or from
// mirror-like reflections: matte surfaces already receive its light directly.
Color sky_color(const World& world, const Vec3& dir, bool with_sun);

// Everything but the camera, from the scene file: render limits, sky, sun, lamps, fog
// and objects. `triangles` receives the number of triangles of the objects.
World build_world(const Config& config, std::size_t& triangles);
