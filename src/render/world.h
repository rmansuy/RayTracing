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
