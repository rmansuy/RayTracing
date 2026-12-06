// The path tracer on tiny scenes whose answer is known: lamps, sun highlights,
// metallic flakes, self-lit surfaces, window panes, fog.

#include <catch_amalgamated.hpp>

#include <cmath>
#include <string>

#include "core/sampling.h"
#include "helpers.h"
#include "render/camera.h"
#include "render/integrator.h"
#include "render/optics.h"
#include "render/world.h"

using Catch::Matchers::WithinAbs;

namespace {

std::string with(std::string scene, const std::string& from, const std::string& to) {
    scene.replace(scene.find(from), from.size(), to);
    return scene;
}

World world_of(const std::string& scene) {
    std::size_t triangles = 0;
    return build_world(load_text(scene), triangles);
}

// Average color seen along the ray, over many samples.
Color seen(const World& world, const Point3& from, const Vec3& dir, int samples = 200) {
    Rng rng{42};
    Color sum{0, 0, 0};
    for (int i = 0; i < samples; ++i) sum += trace(world, Ray{from, dir, 0}, Path{}, rng);
    return sum / samples;
}

const std::string kFloor = "[material floor]\ntype = diffuse\ncolor = 0.5 0.5 0.5\n"
                           "[plane floor]\ny = 0\nhalf_size = 20\nmaterial = floor\n";

}  // namespace

TEST_CASE("Self-lit surfaces show their own color", "[shading]") {
    const World w = world_of(kMinimalScene + "[material neon]\ntype = light\ncolor = 3 2 1\n"
                                             "[box sign]\nmin = -1 -1 -1\nmax = 1 1 1\nmaterial = neon\n");
    const Color c = seen(w, {0, 0, 5}, {0, 0, -1}, 1);
    CHECK(c.x == 3);
    CHECK(c.z == 1);
}

TEST_CASE("A lamp lights a matte floor by the inverse square of the distance", "[shading][lights]") {
    const std::string bulb = "[light bulb]\nposition = 0 2 0\nintensity = 10\ncolor = 1 1 1\nradius = 0.001\n";
    // Straight below the lamp: albedo * intensity / distance^2.
    CHECK_THAT(seen(world_of(kMinimalScene + kFloor + bulb), {0, 5, 0}, {0, -1, 0}).x, WithinAbs(0.5 * 10 / 4, 1e-3));

    // A box between the lamp and the floor casts a shadow.
    const World shadowed = world_of(kMinimalScene + kFloor + bulb +
                                    "[box roof]\nmin = -0.5 0.9 -0.5\nmax = 0.5 1.1 0.5\nmaterial = floor\n");
    CHECK(seen(shadowed, {0, 0.5, 0}, {0, -1, 0}).x == 0);

    // A spotlight pointing up leaves the floor dark.
    const World spot = world_of(kMinimalScene + kFloor +
                                "[light spot]\nposition = 0 2 0\nintensity = 10\ncolor = 1 1 1\ndirection = 0 1 0\ncone = 30\n");
    CHECK(seen(spot, {0, 5, 0}, {0, -1, 0}).x == 0);
}

TEST_CASE("Sun highlights and metallic flakes", "[shading]") {
    const std::string sunny = with(kMinimalScene, "sun = 0", "sun = 1");
    auto floor = [](const std::string& extra) {
        return "[material floor]\ntype = diffuse\ncolor = 0.5 0.5 0.5\n" + extra +
               "[plane floor]\ny = 0\nhalf_size = 20\nmaterial = floor\n";
    };
    const double matte = seen(world_of(sunny + floor("")), {0, 5, 0}, {0, -1, 0}).x;
    CHECK_THAT(matte, WithinAbs(0.5, 1e-3));  // sun straight above: albedo * sun
    const double glossy = seen(world_of(sunny + floor("specular = 0.3\n")), {0, 5, 0}, {0, -1, 0}).x;
    CHECK_THAT(glossy - matte, WithinAbs(0.3, 1e-3));
    const Color sparkle =
        seen(world_of(sunny + floor("flakes = 0.4\nflake_spread = 0.001\nflake_color = 1 0.5 0.5\n")), {0, 5, 0}, {0, -1, 0});
    CHECK_THAT(sparkle.x - matte, WithinAbs(0.4, 0.01));
    CHECK_THAT(sparkle.y - matte, WithinAbs(0.2, 0.01));
}

TEST_CASE("A window pane lets the view through, tinted, plus a reflection", "[shading]") {
    const std::string bright_sky = with(kMinimalScene, "red = 0\ngreen = 0\nblue = 0", "red = 1\ngreen = 1\nblue = 1");
    const World w = world_of(bright_sky + "[material pane]\ntype = thin_glass\ncolor = 0.5 0.5 0.5\nior = 1.5\n"
                                          "[surface pane]\nu = -1 1 2\nv = -1 1 2\nx = u\ny = v\nz = 0\nmaterial = pane\n");
    const double kr = reflectance(1, 1 / 1.5);
    CHECK_THAT(seen(w, {0.1, 0.2, 5}, {0, 0, -1}, 1).x, WithinAbs(kr + (1 - kr) * 0.5, 1e-9));
}

TEST_CASE("Fog: light of the sky and of the lamps scattered towards the eye", "[shading][fog]") {
    const std::string foggy = kMinimalScene + "[fog]\ndensity = 0.1\nrange = 10\nambient = 1 1 1\n";
    // Looking at an empty black sky through 10 m of even fog: 1 - e^-1 of the ambient light.
    const double ambient_only = seen(world_of(foggy), {0, 0, 0}, {1, 0, 0}, 1).x;
    CHECK_THAT(ambient_only, WithinAbs(1 - std::exp(-1.0), 1e-9));
    // An object behind the fog is dimmed by e^-1 (what it sends back here: its own light).
    const double dimmed = seen(world_of(foggy + "[material neon]\ntype = light\ncolor = 1 1 1\n"
                                                "[box wall]\nmin = 10 -5 -5\nmax = 11 5 5\nmaterial = neon\n"),
                               {0, 0, 0}, {1, 0, 0}, 1)
                              .x;
    CHECK_THAT(dimmed, WithinAbs(std::exp(-1.0) + (1 - std::exp(-1.0)), 1e-9));
    // A lamp near the line of sight, and the sun, add their glow.
    const double lamp = seen(world_of(foggy + "[light bulb]\nposition = 5 1 0\nintensity = 20\ncolor = 1 1 1\n"),
                             {0, 0, 0}, {1, 0, 0}).x;
    CHECK(lamp > ambient_only + 0.01);
    const double sun = seen(world_of(with(foggy, "sun = 0", "sun = 5")), {0, 0, 0}, {1, 0, 0}).x;
    CHECK(sun > ambient_only + 0.01);
}

TEST_CASE("Camera: aim, field of view and depth of field", "[camera]") {
    auto camera = [](const std::string& extra) {
        return Camera(load_text("[camera]\nlook_from = 0 0 10\nlook_at = 0 0 0\nup = 0 1 0\nfov = 90\n" + extra)
                          .get("camera"),
                      200, 100);
    };
    Rng rng{1};
    // The middle of the image looks at look_at; the top edge is 45 degrees above.
    const Camera sharp = camera("");
    const Ray middle = sharp.ray(100, 50, 0, 0, 0.25, rng);
    CHECK(middle.time == 0.25);
    CHECK_THAT(unit_vector(middle.direction).z, WithinAbs(-1, 1e-12));
    const Vec3 top = unit_vector(sharp.ray(100, 0, 0, 0, 0, rng).direction);
    CHECK_THAT(top.y, WithinAbs(-top.z, 1e-12));

    // With an aperture the rays start from different points of the lens, but meet again
    // on the plane in focus.
    const Camera lens = camera("aperture = 0.5\nfocus_distance = 4\n");
    const Ray a = lens.ray(30, 70, 0.5, 0.5, 0, rng), b = lens.ray(30, 70, 0.5, 0.5, 0, rng);
    CHECK((a.origin - b.origin).length() > 1e-6);
    CHECK((a.at(1) - b.at(1)).length() < 1e-12);
    CHECK_THAT(a.at(1).z, WithinAbs(6, 1e-12));

    CHECK_THROWS_WITH(camera("focus_distance = 0\n"), Catch::Matchers::ContainsSubstring("'focus_distance' must be positive"));
    CHECK_THROWS_WITH(Camera(load_text("[camera]\nlook_from = 1 1 1\nlook_at = 1 1 1\nup = 0 1 0\nfov = 40\n").get("camera"), 10, 10),
                      Catch::Matchers::ContainsSubstring("must be different points"));
}

TEST_CASE("Shadows of moving objects and through holes", "[shading][motion]") {
    const std::string sunny = with(kMinimalScene, "sun = 0", "sun = 1");
    // A roof sliding by 4 m during the exposure: above the point at the start only.
    const World moving = world_of(sunny + kFloor +
                                  "[motion slide]\nshift = 4 0 0\n"
                                  "[box roof]\nmin = -1 2 -1\nmax = 1 2.1 1\nmaterial = floor\nmotion = slide\n");
    const Point3 p{-2, 0.001, 0};
    CHECK(visibility(moving, p, {0, 1, 0}, -0.5).x == 0);
    CHECK(visibility(moving, p, {0, 1, 0}, 0.5).x == 1);

    // A roof with a hole in its middle lets the sun through there only.
    const World holed = world_of(sunny + kFloor +
                                 "[box roof]\nmin = -2 2 -2\nmax = 2 2.1 2\nmaterial = floor\nregions = hole\n"
                                 "[region hole]\nwhen = abs(x) < 0.5 and abs(z) < 0.5\nmaterial = hole\n");
    CHECK(visibility(holed, {0, 0.001, 0}, {0, 1, 0}, 0).x == 1);
    CHECK(visibility(holed, {1, 0.001, 1}, {0, 1, 0}, 0).x == 0);
}

TEST_CASE("Trace settings and sun come from [render], [sky] and [lighting]", "[world]") {
    const TraceSettings t = TraceSettings::read(load_text(kMinimalScene));
    CHECK(t.max_depth == 8);
    CHECK(t.epsilon == 0.0001);
    CHECK(t.min_contribution == 0.01);  // default
    CHECK(t.bounces == 0);
    CHECK(t.bounce_limit == 4);  // default
    const World w = world_of(with(with(kMinimalScene, "sun = 0", "sun = 2\nsun_softness = 1"), "sun_direction = 0 1 0",
                                  "sun_direction = 0 3 4"));
    CHECK_THAT(w.sun.direction.z, WithinAbs(0.8, 1e-12));
    CHECK_THAT(dot(w.sun.u, w.sun.direction), WithinAbs(0, 1e-12));
    CHECK_THAT(w.sun.light.x, WithinAbs(2, 1e-12));
    CHECK_THAT(w.sun.radius, WithinAbs(std::tan(kPi / 180), 1e-12));
}
