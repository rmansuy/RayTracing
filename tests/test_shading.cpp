// The path tracer on tiny scenes whose answer is known: lamps, sun highlights,
// metallic flakes, self-lit surfaces, window panes, fog.

#include <catch_amalgamated.hpp>

#include <algorithm>
#include <cmath>
#include <string>

#include "core/color.h"
#include "core/sampling.h"
#include "helpers.h"
#include "scene/config.h"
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

TEST_CASE("Lamps chosen by chance bring the same light on average", "[shading][lights]") {
    // Ten lamps of different strengths around a matte floor, a glossy patch and fog: with
    // lamp_rays = 2, most points send shadow rays to only some of them.
    std::string lamps;
    for (int k = 0; k < 10; ++k)
        lamps += "[light lamp" + std::to_string(k) + "]\nposition = " + std::to_string(-9 + 2 * k) + " " +
                 std::to_string(1 + k % 3) + " " + std::to_string(k % 2 == 0 ? 2 : -3) + "\nintensity = " +
                 std::to_string(2 + 3 * k) + "\ncolor = 1 0.9 0.8\nradius = 0.1\n";
    const std::string scene = kMinimalScene + kFloor + lamps +
                              "[material wet]\ntype = paint\ncolor = 0.2 0.2 0.2\nshine = 0.05\nroughness = 0.3\n"
                              "[box patch]\nmin = 1 0 -1\nmax = 3 0.01 1\nmaterial = wet\n"
                              "[fog]\ndensity = 0.05\nrange = 30\nambient = 0 0 0\n";
    const World every = world_of(scene);
    const World chosen = world_of(with(scene, "sun = 0", "sun = 0\nlamp_rays = 2"));
    REQUIRE(chosen.settings.lamp_rays == 2);
    const Point3 eye{-6, 2, 0};
    for (const Point3& target : {Point3{-4, 0, 0.5}, Point3{2, 0, 0}, Point3{6, 0, -1}, Point3{0, 3, 8}}) {
        const Color a = seen(every, eye, target - eye, 20000), b = seen(chosen, eye, target - eye, 20000);
        CHECK(a.x > 0.01);
        CHECK_THAT(b.x / a.x, WithinAbs(1, 0.03));
        CHECK_THAT(b.z / a.z, WithinAbs(1, 0.03));
    }
}

TEST_CASE("Trace settings and sun come from [render], [sky] and [lighting]", "[world]") {
    const TraceSettings t = TraceSettings::read(load_text(kMinimalScene));
    CHECK(t.max_depth == 8);
    CHECK(t.epsilon == 0.0001);
    CHECK(t.min_contribution == 0.01);  // default
    CHECK(t.bounces == 0);
    CHECK(t.bounce_limit == 4);  // default
    CHECK(t.lamp_rays == 0);     // default: a shadow ray to every lamp
    CHECK_THROWS_AS(TraceSettings::read(load_text(with(kMinimalScene, "sun = 0", "sun = 0\nlamp_rays = -1"))), ConfigError);
    const World w = world_of(with(with(kMinimalScene, "sun = 0", "sun = 2\nsun_softness = 1"), "sun_direction = 0 1 0",
                                  "sun_direction = 0 3 4"));
    CHECK_THAT(w.sun.direction.z, WithinAbs(0.8, 1e-12));
    CHECK_THAT(dot(w.sun.u, w.sun.direction), WithinAbs(0, 1e-12));
    CHECK_THAT(w.sun.light.x, WithinAbs(2, 1e-12));
    CHECK_THAT(w.sun.radius, WithinAbs(std::tan(kPi / 180), 1e-12));
}

TEST_CASE("Rough reflections keep the light of an even sky", "[shading][roughness]") {
    const std::string bright_sky = with(kMinimalScene, "red = 0\ngreen = 0\nblue = 0", "red = 1\ngreen = 1\nblue = 1");
    auto ball = [&](const std::string& roughness) {
        return world_of(bright_sky + "[material steel]\ntype = metal\ncolor = 0.8 0.8 0.8\nroughness = " + roughness +
                        "\n[ellipsoid ball]\ncenter = 0 0 0\nradii = 1 1 1\nmaterial = steel\n");
    };
    // Under a sky that is the same everywhere, blurring the reflection changes nothing:
    // a mirror gives exactly tint * sky, a rough surface the same or a little less
    // (facets hidden by others), never more.
    CHECK_THAT(seen(ball("0"), {0, 0, 5}, {0, 0, -1}, 1).x, WithinAbs(0.8, 1e-9));
    // The rougher, the more facets hide one another: up to a fifth of the light at 0.6.
    struct Case { const char* roughness; double face_on, grazing; };
    for (const Case& c : {Case{"0.1", 0.99, 0.95}, Case{"0.3", 0.96, 0.85}, Case{"0.6", 0.78, 0.6}}) {
        const double face_on = seen(ball(c.roughness), {0, 0, 5}, {0, 0, -1}, 4000).x;
        CHECK(face_on <= 0.8 + 0.005);
        CHECK(face_on > 0.8 * c.face_on);
        const double grazing = seen(ball(c.roughness), {0.95, 0, 5}, {0, 0, -1}, 4000).x;
        CHECK(grazing <= 0.8 + 0.01);
        CHECK(grazing > 0.8 * c.grazing);
    }
    CHECK_THROWS_WITH(ball("1.5"), Catch::Matchers::ContainsSubstring("'roughness' must be between 0 and 1"));
}

TEST_CASE("Rough reflections stretch at grazing angles", "[shading][roughness]") {
    // A small bright square lies far away on a rough floor seen at a low angle. Its
    // reflection spreads much further along the line of sight than across it.
    const World w = world_of(kMinimalScene +
                             "[material wet]\ntype = metal\ncolor = 1 1 1\nroughness = 0.25\n"
                             "[material neon]\ntype = light\ncolor = 1 1 1\n"
                             "[plane floor]\ny = 0\nhalf_size = 200\nmaterial = wet\n"
                             "[box lamp]\nmin = 19.5 0.5 -0.5\nmax = 20.5 1.5 0.5\nmaterial = neon\n");
    const Point3 eye{0, 1, 0};
    auto floor_at = [&](double x, double z) { return seen(w, eye, Vec3{x, 0, z} - eye, 3000).x; };
    // The mirror image of the lamp is seen on the floor around x = 10. Moved by the same
    // angle on the screen (about 2.9 degrees), the glow remains along the line of sight
    // (nearer the eye) but is gone to the side.
    const double centre = floor_at(10, 0);
    const double nearer = floor_at(6.6, 0);  // 2.9 degrees lower on the screen
    const double aside = floor_at(10, 0.51);  // 2.9 degrees to the side
    CHECK(centre > 0.2);
    CHECK(nearer > 3 * aside);
}

TEST_CASE("Lamps leave a stretched glint on a rough glossy floor", "[shading][roughness]") {
    // Same view as above, with a lamp (a point light, never hit by a ray) instead of the
    // bright square: its glint is found by aiming at the lamp from the floor.
    const std::string floor = "[plane floor]\ny = 0\nhalf_size = 200\nmaterial = wet\n";
    const std::string bulb = "[light bulb]\nposition = 20 1 0\nintensity = 100\ncolor = 1 1 1\n";
    auto wet = [](const std::string& roughness) {
        return "[material wet]\ntype = metal\ncolor = 1 1 1\nroughness = " + roughness + "\n";
    };
    const World lit = world_of(kMinimalScene + wet("0.25") + floor + bulb);
    const World unlit = world_of(kMinimalScene + wet("0.25") + floor);
    const World sharp = world_of(kMinimalScene + wet("0") + floor + bulb);
    const World sharp_unlit = world_of(kMinimalScene + wet("0") + floor);
    const Point3 eye{0, 1, 0};
    auto glint = [&](const World& with, const World& without, double x, double z) {
        return seen(with, eye, Vec3{x, 0, z} - eye, 3000).x - seen(without, eye, Vec3{x, 0, z} - eye, 3000).x;
    };
    const double centre = glint(lit, unlit, 10, 0);
    const double nearer = glint(lit, unlit, 6.6, 0);
    const double aside = glint(lit, unlit, 10, 0.51);
    CHECK(centre > 0.2);
    CHECK(centre > nearer);
    CHECK(nearer > 3 * aside);
    CHECK(aside >= 0);
    // A sharp mirror shows no glint: a point light has no image to reflect.
    CHECK(glint(sharp, sharp_unlit, 10, 0) == 0);
}

TEST_CASE("An object can be told to cast no shadow", "[shading][shadow]") {
    const std::string sunny = with(kMinimalScene, "sun = 0", "sun = 1");
    const std::string roof = "[box roof]\nmin = -1 2 -1\nmax = 1 2.1 1\nmaterial = floor\n";
    const World solid = world_of(sunny + kFloor + roof);
    const World ghost = world_of(sunny + kFloor + roof + "shadow = no\n");
    const World sliding = world_of(sunny + kFloor + "[motion slide]\nshift = 4 0 0\n" + roof +
                                   "shadow = no\nmotion = slide\n");
    const Point3 under{0, 0.001, 0};
    CHECK(visibility(solid, under, {0, 1, 0}, 0).x == 0);
    CHECK(visibility(ghost, under, {0, 1, 0}, 0).x == 1);
    CHECK(visibility(sliding, under, {0, 1, 0}, 0).x == 1);

    // It is still seen, and still where its motion puts it.
    const Ray up{under, {0, 1, 0}, 0};
    const auto seen_ghost = closest_hit(ghost, up);
    REQUIRE(seen_ghost);
    CHECK_THAT(seen_ghost->t, WithinAbs(1.999, 1e-9));
    CHECK(closest_hit(sliding, Ray{under, {0, 1, 0}, 0}));
    CHECK_FALSE(closest_hit(sliding, Ray{under, {0, 1, 0}, 0.5}));
}

// ---- The tree of rays ----

namespace {

// The plain way to write the tracer: a function that calls itself for every ray that
// starts from what was hit. `trace` must give the very same result without doing so.
Color trace_by_calling_itself(const World& world, const Ray& r, const Path& path, Rng& rng, int& rays) {
    ++rays;
    const Step step = trace_step(world, r, path, rng);
    Color light = step.surface.light;
    for (int i = 0; i < step.surface.count; ++i) {
        const Branch& b = step.surface.branches[i];
        light += b.weight * limited(trace_by_calling_itself(world, b.ray, b.path, rng, rays), b.limit);
    }
    return step.through * light + step.glow;
}

}  // namespace

TEST_CASE("The tracer follows the tree of rays without calling itself", "[shading][tree]") {
    // Every kind of material, with fog, sun and a lamp: a glass ball on a glossy floor,
    // between a rough metal wall and a window pane.
    const World world = world_of(
        "[render]\nmax_depth = 9\nepsilon = 0.0001\nmin_contribution = 0.0001\n"
        "[camera]\nlook_from = 0 1 5\nlook_at = 0 0.5 0\nup = 0 1 0\nfov = 50\naperture = 0\nfocus_distance = 5\n"
        "[sky]\nred = 0.3\ngreen = 0.4\nblue = 0.6 + 0.3 * y\nsun_direction = 1 2 1\nsun_color = 4 4 3\nsun_glow = 2\nsun_size = 300\n"
        "[lighting]\nsun = 2\nbounces = 3\nbounce_limit = 1.5\n"
        "[fog]\ndensity = 0.05\nheight = 3\n"
        "[light bulb]\nposition = -1 2 1\nintensity = 6\ncolor = 1 0.8 0.6\n"
        "[material floor]\ntype = paint\ncolor = 0.5 0.3 0.2\nshine = 0.1\nroughness = 0.2\nflakes = 0.3\n"
        "[material ball]\ntype = glass\ncolor = 0.9 1 0.9\n"
        "[material wall]\ntype = metal\ncolor = 0.9 0.8 0.6\nroughness = 0.3\n"
        "[material pane]\ntype = thin_glass\ncolor = 0.8 0.9 1\n"
        "[material matte]\ntype = diffuse\ncolor = 0.7 0.7 0.7\nspecular = 0.2\n"
        "[material neon]\ntype = light\ncolor = 3 1 1\n"
        "[plane floor]\ny = 0\nhalf_size = 20\nmaterial = floor\n"
        "[ellipsoid ball]\ncenter = 0 0.6 0\nradii = 0.6 0.6 0.6\nmaterial = ball\n"
        "[box wall]\nmin = -3 0 -2\nmax = -2.8 2 2\nmaterial = wall\n"
        "[box pane]\nmin = 1.5 0 -2\nmax = 1.55 2 2\nmaterial = pane\n"
        "[box block]\nmin = -1 0 -3\nmax = 1 1.5 -2.5\nmaterial = matte\n"
        "[box sign]\nmin = 2 0.5 -3\nmax = 2.5 1 -2.9\nmaterial = neon\n");

    Rng aim{7};
    int rays = 0, deepest = 0, samples_with_two_branches = 0;
    for (int i = 0; i < 4000; ++i) {
        const Ray r{{0, 1, 5}, Vec3{4 * random_double(aim) - 2, 1.2 * random_double(aim) - 0.9, -5}, random_double(aim) - 0.5};
        Rng one{static_cast<Rng::result_type>(100 + i)}, other = one;
        int count = 0;
        const Color expected = trace_by_calling_itself(world, r, Path{}, one, count);
        const Color found = trace(world, r, Path{}, other);
        REQUIRE(found.x == expected.x);
        REQUIRE(found.y == expected.y);
        REQUIRE(found.z == expected.z);
        REQUIRE(one == other);  // the same random numbers were used
        rays += count;
        deepest = std::max(deepest, count);
        if (trace_step(world, r, Path{}, one).surface.count == 2) ++samples_with_two_branches;
    }
    // The comparison did go through real trees, not single rays.
    CHECK(rays > 3 * 4000);
    CHECK(deepest > 12);
    CHECK(samples_with_two_branches > 1000);
}

TEST_CASE("The longest chain of rays has a limit", "[shading][tree]") {
    CHECK_THROWS_WITH(world_of(with(kMinimalScene, "max_depth = 8", "max_depth = 65")),
                      Catch::Matchers::ContainsSubstring("'max_depth' must be between 1 and 64"));
    CHECK_THROWS_WITH(world_of(with(kMinimalScene, "max_depth = 8", "max_depth = 0")),
                      Catch::Matchers::ContainsSubstring("'max_depth' must be between 1 and 64"));
    // At the limit, a ray trapped between two mirrors still ends.
    const World hall = world_of(with(kMinimalScene, "max_depth = 8", "max_depth = 64\nmin_contribution = 0") +
                                "[material mirror]\ntype = metal\ncolor = 1 1 1\n"
                                "[box left]\nmin = -2 -50 -50\nmax = -1 50 50\nmaterial = mirror\n"
                                "[box right]\nmin = 1 -50 -50\nmax = 2 50 50\nmaterial = mirror\n");
    Rng rng{1};
    CHECK(trace(hall, Ray{{0, 0, 0}, {1, 0.01, 0}, 0}, Path{}, rng).length() == 0);
}
