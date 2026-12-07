// The scene as tables for the graphics processor, checked here without one: walking the
// tables must find what the engine finds.

#include <catch_amalgamated.hpp>

#include <cmath>
#include <bit>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/color.h"
#include "core/sampling.h"
#include "geometry/mesh_builders.h"
#include "geometry/objects.h"
#include "gpu/formula_wgsl.h"
#include "gpu/tables.h"
#include "gpu/tracer.h"
#include "helpers.h"
#include "render/camera.h"
#include "render/integrator.h"
#include "render/renderer.h"
#include "render/world.h"

using Catch::Matchers::WithinAbs;

namespace {

// A floor, a ball, a ring, and a box that slides and spins during the exposure.
Scene some_scene() {
    Scene scene;
    scene.materials.list.resize(3);
    Part still;
    add_plane_y(still.mesh, -1, 20, 0);
    add_ellipsoid(still.mesh, {0, 0, 0}, {1, 0.8, 1.2}, {}, 1, -1, 32, 16);
    add_torus(still.mesh, {2.5, 0, 0}, {1, 0, 0}, {0, 0, 1}, 1, 0.3, {}, 2, -1, 32, 12);
    still.mesh.finalize();
    scene.parts.push_back(std::move(still));

    Part box;
    add_box(box.mesh, {-3.5, -0.5, -0.5}, {-2.5, 0.5, 0.5}, {}, 1);
    box.mesh.finalize();
    box.moving = true;
    box.motion.shift = {0.5, 0.2, 0};
    box.motion.angle = 0.8;
    box.motion.axis = {0, 1, 0};
    box.motion.center = {-3, 0, 0};
    scene.parts.push_back(std::move(box));

    scene.parts.emplace_back();  // a part with nothing in it
    scene.parts.back().mesh.finalize();
    return scene;
}

}  // namespace

TEST_CASE("The tables hold the whole scene, part after part", "[gpu]") {
    const Scene scene = some_scene();
    const gpu::Tables tables = gpu::flatten(scene);
    REQUIRE(tables.parts.size() == 3);
    std::size_t triangles = 0;
    for (const Part& part : scene.parts) triangles += part.mesh.triangle_count();
    REQUIRE(tables.triangles.size() == triangles);

    CHECK(tables.parts[0].root == 0);
    CHECK(tables.parts[0].moving == 0);
    CHECK(tables.parts[1].root == scene.parts[0].mesh.nodes().size());
    CHECK(tables.parts[1].moving == 1);
    CHECK(tables.parts[1].angle == 0.8f);
    CHECK(tables.parts[2].root == gpu::kNothing);

    // Every triangle is listed once, and every leaf points inside the table.
    std::vector<int> seen(triangles, 0);
    for (const gpu::Triangle& t : tables.triangles) {
        REQUIRE(t.id < triangles);
        ++seen[t.id];
    }
    for (const int n : seen) REQUIRE(n == 1);
    std::size_t in_leaves = 0;
    for (const gpu::Node& node : tables.nodes) {
        if ((node.b & gpu::kLeaf) != 0) {
            const std::uint32_t count = node.b & ~gpu::kLeaf;
            REQUIRE(node.a + count <= triangles);
            in_leaves += count;
        } else {
            REQUIRE(node.a < tables.nodes.size());
            REQUIRE(node.b < tables.nodes.size());
        }
    }
    CHECK(in_leaves == triangles);
}

TEST_CASE("Walking the tables finds the hits of the engine", "[gpu]") {
    const Scene scene = some_scene();
    const gpu::Tables tables = gpu::flatten(scene);

    Rng rng(5);
    const int count = 20000;
    int hits = 0, on_moving = 0, differ = 0;
    for (int i = 0; i < count; ++i) {
        // From around the scene towards a point near its middle.
        gpu::Ray flat{};
        const Vec3 from = 8.0 * unit_vector(random_in_unit_sphere(rng) + Vec3{0, 0.4, 0});
        const Vec3 to = Vec3{4 * random_double(rng) - 2, random_double(rng) - 0.5, 2 * random_double(rng) - 1};
        const Vec3 dir = to - from;
        flat.origin[0] = static_cast<float>(from.x);
        flat.origin[1] = static_cast<float>(from.y);
        flat.origin[2] = static_cast<float>(from.z);
        flat.direction[0] = static_cast<float>(dir.x);
        flat.direction[1] = static_cast<float>(dir.y);
        flat.direction[2] = static_cast<float>(dir.z);
        flat.time = static_cast<float>(random_double(rng) - 0.5);
        // The engine is given the very same ray (the one single precision holds).
        const Ray ray{{flat.origin[0], flat.origin[1], flat.origin[2]},
                      {flat.direction[0], flat.direction[1], flat.direction[2]},
                      flat.time};

        const auto expected = closest_hit(scene, ray, 1e-4);
        const gpu::FirstHit found = gpu::first_hit(tables, flat, 1e-4f);
        if (expected.has_value() != (found.triangle != gpu::kNothing)) {
            ++differ;  // a ray that grazes an edge may fall on either side
            continue;
        }
        if (!expected) continue;
        ++hits;
        const gpu::Triangle& tri = tables.triangles[found.triangle];
        if (std::abs(found.t - expected->t) > 1e-4) {
            ++differ;
            continue;
        }
        REQUIRE(tri.material == static_cast<std::uint32_t>(expected->material));
        if (tri.id >= scene.parts[0].mesh.triangle_count()) ++on_moving;
    }
    CHECK(hits > count / 2);
    CHECK(on_moving > 100);  // the moving box was met too, where it was at the time of the ray
    CHECK(differ < count / 1000);
}

TEST_CASE("The rays of the tables are the rays of the renderer", "[gpu]") {
    const int width = 64, height = 48, samples = 16;
    const Camera camera(load_text("[camera]\nlook_from = 3 2 10\nlook_at = 0 0 0\nup = 0 1 0\nfov = 50\n"
                                  "aperture = 0.3\nfocus_distance = 9\n")
                            .get("camera"),
                        width, height);
    gpu::View view = gpu::make_view(camera, width, height, samples, 0.001);
    CHECK(view.grid == 4);
    CHECK(view.t_min == 0.001f);

    for (std::uint32_t s : {0u, 5u, 15u}) {
        view.sample = s;
        for (std::uint32_t j = 0; j < static_cast<std::uint32_t>(height); j += 7) {
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(width); i += 5) {
                // What the renderer does for this sample of this pixel.
                Rng rng{s, std::uint64_t{j} * width + i};
                const std::uint32_t square = s * 7919u % 16;  // the squares of the grid, out of order
                const double du = (square % 4 + random_double(rng)) / 4, dv = (square / 4 + random_double(rng)) / 4;
                const Ray expected = camera.ray(static_cast<int>(i), static_cast<int>(j), du, dv, 0.0, rng);
                const double time = (s * 7919LL % samples + random_double(rng)) / samples - 0.5;

                const gpu::Ray ray = gpu::camera_ray(view, i, j);
                for (int k = 0; k < 3; ++k) {
                    REQUIRE_THAT(ray.origin[k], WithinAbs(expected.origin[k], 1e-5));
                    REQUIRE_THAT(ray.direction[k], WithinAbs(expected.direction[k], 1e-5));
                }
                REQUIRE_THAT(ray.time, WithinAbs(time, 1e-6));
            }
        }
    }
}

namespace {

// A ball and a box cut and painted by regions whose formulas use about everything the
// formula language has.
const std::string kRegionScene =
    kMinimalScene +
    "[material white]\ntype = diffuse\ncolor = 0.8 0.8 0.8\n"
    "[material red]\ntype = diffuse\ncolor = 0.8 0.1 0.1\n"
    "[material blue]\ntype = diffuse\ncolor = 0.1 0.1 0.8\n"
    "[curve bump]\n-1 0\n-0.3 0.5\n0.2 0.1\n1 0.6\n"
    "[function ring]\nargs = a b r\nvalue = abs(hypot(a, b) - r) < 0.05\n"
    "[region window]\nwhen = ring(x, y, 0.5) and z > 0\nmaterial = hole\n"
    "[region stripes]\nwhen = mod(atan2(z, x) + rad(10), 0.5) < 0.2 and y < bump(x) ^ 2\nmaterial = red\n"
    "[region cloud]\nwhen = fbm(3 * x, 3 * y, 3 * z) > 0.1 or noise(x * 7, y, z) > 0.6\nmaterial = blue\n"
    "[region cut]\nlet k = smoothstep(-1, 1, x)\nwhen = if(k > 0.5, sin(9 * y) > 0.3, not (cos(9 * z) > 0.3)) "
    "and clamp(sq(x) + spow(y, 3), 0, 1) != round(0.2) and max(x, min(y, z)) <= 0.9 and sign(x) * sqrt(abs(x)) "
    ">= -0.95 and exp(x) > 0.4 and log(2 + x) > -1 and tan(x) < 5 and asin(clamp(y, -1, 1)) + acos(0) + atan(z) "
    "> -9 and floor(4 * x) + ceil(x) != 7 and mix(x, y, 0.3) == mix(x, y, 0.3) and pow(2, x) > -x\n"
    "material = hole\n"
    "[ellipsoid ball]\ncenter = -1.2 0 0\nradii = 1 1 1\nmaterial = white\nregions = window stripes cloud\n"
    "[box crate]\nmin = 0.4 -0.8 -0.8\nmax = 2 0.8 0.8\nmaterial = white\nregions = cut cloud\n";

}  // namespace

TEST_CASE("The formulas in single precision give the values of the engine", "[gpu][formula]") {
    std::size_t triangles = 0;
    const World world = build_world(load_text(kRegionScene), triangles);
    const Materials& materials = world.objects.materials;
    const gpu::Tables tables = gpu::flatten(world.objects);
    REQUIRE(tables.regions.size() == materials.regions.size());
    REQUIRE(tables.regions.size() == 4);
    REQUIRE(tables.curves.size() == 1);
    CHECK(tables.regions[0].material == gpu::kNothing);

    Rng rng(9);
    int differ = 0;
    const int count = 5000;
    for (int i = 0; i < count; ++i) {
        float at[3];
        for (float& c : at) c = static_cast<float>(3 * random_double(rng) - 1.5);
        for (std::size_t r = 0; r < tables.regions.size(); ++r) {
            double slots[expr::kMaxSlots];
            const double expected = *Material::evaluate(materials.regions[r].when, {at[0], at[1], at[2]}, *materials.tables, slots);
            float flat[expr::kMaxSlots];
            flat[0] = at[0];
            flat[1] = at[1];
            flat[2] = at[2];
            gpu::run_program(tables, tables.regions[r].program, flat);
            // Yes or no: only a point on the very edge of a region may fall on the other side.
            if ((expected != 0) != (flat[tables.programs[tables.regions[r].program].results] != 0)) ++differ;
        }
    }
    CHECK(differ < 10);
}

TEST_CASE("Walking the tables cuts the holes and picks the materials of the regions", "[gpu][formula]") {
    std::size_t triangles = 0;
    const World world = build_world(load_text(kRegionScene), triangles);
    const gpu::Tables tables = gpu::flatten(world.objects);
    REQUIRE(tables.surfaces.size() == 2);

    Rng rng(11);
    const int count = 20000;
    int differ = 0, through_holes = 0, hits = 0;
    int with_material[3] = {};
    for (int i = 0; i < count; ++i) {
        gpu::Ray flat{};
        const Vec3 from = 6.0 * unit_vector(random_in_unit_sphere(rng) + Vec3{0, 0, 0.3});
        const Vec3 dir = Vec3{4 * random_double(rng) - 2.2, 1.6 * random_double(rng) - 0.8, 1.6 * random_double(rng) - 0.8} - from;
        for (int k = 0; k < 3; ++k) {
            flat.origin[k] = static_cast<float>(from[k]);
            flat.direction[k] = static_cast<float>(dir[k]);
        }
        const Ray ray{{flat.origin[0], flat.origin[1], flat.origin[2]}, {flat.direction[0], flat.direction[1], flat.direction[2]}, 0};

        const auto expected = closest_hit(world.objects, ray, 1e-4);
        const gpu::FirstHit found = gpu::first_hit(tables, flat, 1e-4f);
        if (expected.has_value() != (found.triangle != gpu::kNothing)) {
            ++differ;
            continue;
        }
        if (!expected) continue;
        ++hits;
        if (std::abs(found.t - expected->t) > 1e-4 || found.material != static_cast<std::uint32_t>(expected->material)) {
            ++differ;
            continue;
        }
        REQUIRE(found.material < 3);
        ++with_material[found.material];
        // A hit on the far side of an object means the ray went in through a hole.
        if (expected->t > 1.02 && !expected->front_face) ++through_holes;
    }
    CHECK(hits > count / 2);
    for (const int n : with_material) CHECK(n > 300);
    CHECK(through_holes > 100);
    CHECK(differ < count / 200);  // edges of triangles and of regions
}

TEST_CASE("The surface found by walking the tables is the one of the engine", "[gpu][surface]") {
    // A smooth ball with a relief, a flat box that slides and spins, a ball seen from inside.
    std::size_t triangles = 0;
    const World world = build_world(
        load_text(kMinimalScene +
                  "[material white]\ntype = diffuse\ncolor = 0.8 0.8 0.8\n"
                  "[material rough]\ntype = diffuse\ncolor = 0.5 0.5 0.5\nbump = 0.01 * noise(6 * x, 6 * y, 6 * z)\n"
                  "bump_step = 0.001\n"
                  "[motion slide]\nshift = 0.4 0.1 0\nspin = 30\naxis = 0 1 0\n"
                  "[region window]\nwhen = z > 0.6\nmaterial = hole\n"
                  "[ellipsoid ball]\ncenter = -1.5 0 0\nradii = 1 0.8 1\nmaterial = rough\n"
                  "[ellipsoid shell]\ncenter = 0.2 1.6 0\nradii = 0.7 0.7 0.7\nmaterial = white\nregions = window\n"
                  "[box crate]\nmin = 0.8 -0.6 -0.6\nmax = 2 0.6 0.6\nmaterial = white\nmotion = slide\n"),
        triangles);
    const gpu::Tables tables = gpu::flatten(world.objects);
    REQUIRE(tables.corners.size() == tables.triangles.size());
    REQUIRE(tables.materials.size() == world.objects.materials.list.size());

    Rng rng(21);
    const int count = 20000;
    int differ = 0, hits = 0, from_inside = 0, on_relief = 0, on_moving = 0;
    for (int i = 0; i < count; ++i) {
        gpu::Ray flat{};
        const Vec3 from = 6.0 * unit_vector(random_in_unit_sphere(rng) + Vec3{0, 0, 0.5});
        const Vec3 dir = Vec3{4 * random_double(rng) - 2.3, 2.6 * random_double(rng) - 0.8, 1.4 * random_double(rng) - 0.7} - from;
        for (int k = 0; k < 3; ++k) {
            flat.origin[k] = static_cast<float>(from[k]);
            flat.direction[k] = static_cast<float>(dir[k]);
        }
        flat.time = static_cast<float>(random_double(rng) - 0.5);
        const Ray ray{{flat.origin[0], flat.origin[1], flat.origin[2]}, {flat.direction[0], flat.direction[1], flat.direction[2]}, flat.time};

        const auto expected = closest_hit(world.objects, ray, 1e-4);
        const gpu::SurfaceHit found = gpu::surface_hit(tables, flat, 1e-4f);
        if (expected.has_value() != (found.triangle != gpu::kNothing)) {
            ++differ;
            continue;
        }
        if (!expected) continue;
        ++hits;
        const Vec3 normal{found.normal[0], found.normal[1], found.normal[2]};
        const Vec3 point{found.point[0], found.point[1], found.point[2]};
        if (std::abs(found.t - expected->t) > 1e-4 || found.material != static_cast<std::uint32_t>(expected->material) ||
            (found.front != 0) != expected->front_face || (normal - expected->normal).length() > 2e-2 ||
            (point - expected->point).length() > 1e-3) {
            ++differ;
            continue;
        }
        REQUIRE_THAT(normal.length(), WithinAbs(1, 1e-4));
        if (!expected->front_face) ++from_inside;
        if (world.objects.materials[expected->material].bump) ++on_relief;
        if (tables.parts[1].moving != 0 && tables.triangles[found.triangle].id >= world.objects.parts[0].mesh.triangle_count()) ++on_moving;
    }
    CHECK(hits > count / 2);
    CHECK(from_inside > 50);
    CHECK(on_relief > 1000);
    CHECK(on_moving > 1000);
    CHECK(differ < count / 200);
}

namespace {

// Renders the scene twice, sample by sample: with the tracer of the engine and with the
// one that walks the tables. Returns the share of the samples that differ; `ratio`
// receives the light of the second over the light of the first, per color.
double compare_tracers(const std::string& scene, int width, int height, int samples, Color& ratio, int& lit) {
    const Config config = load_text(scene);
    std::size_t triangles = 0;
    const World world = build_world(config, triangles);
    const Camera camera(config.get("camera"), width, height);
    const gpu::Tables tables = gpu::flatten(world);
    REQUIRE(tables.lighting.part_count == tables.parts.size());
    gpu::View view = gpu::make_view(camera, width, height, samples, world.settings.epsilon);

    int differ = 0;
    lit = 0;
    const std::uint32_t grid = static_cast<std::uint32_t>(std::sqrt(static_cast<double>(samples)));
    Color engine_sum{0, 0, 0}, tables_sum{0, 0, 0};
    for (std::uint32_t s = 0; s < static_cast<std::uint32_t>(samples); ++s) {
        view.sample = s;
        for (std::uint32_t j = 0; j < static_cast<std::uint32_t>(height); ++j) {
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(width); ++i) {
                // What the renderer does for this sample of this pixel.
                Rng rng{s, std::uint64_t{j} * width + i};
                double du = random_double(rng), dv = random_double(rng);
                if (s < grid * grid) {
                    const int square = static_cast<int>(s * 7919LL % (grid * grid));
                    du = (square % grid + du) / grid;
                    dv = (square / grid + dv) / grid;
                }
                Ray ray = camera.ray(static_cast<int>(i), static_cast<int>(j), du, dv, 0.0, rng);
                ray.time = (s * 7919LL % samples + random_double(rng)) / samples - 0.5;
                const Color expected = trace(world, ray, Path{}, rng);

                Rng flat_rng{0};
                const gpu::Ray flat = gpu::camera_ray(view, i, j, flat_rng);
                const gpu::Light found = gpu::trace(tables, flat, flat_rng);
                const Color got{found.color[0], found.color[1], found.color[2]};
                engine_sum += expected;
                tables_sum += got;
                if (brightest(expected) > 0.01) ++lit;
                if ((got - expected).length() > 0.002 + 0.01 * expected.length()) ++differ;
            }
        }
    }
    ratio = {tables_sum.x / engine_sum.x, tables_sum.y / engine_sum.y, tables_sum.z / engine_sum.z};
    return static_cast<double>(differ) / (width * height * samples);
}

// A scene for the whole tracer.
std::string scene_with_everything() {
    // Every kind of material, a computed sky with a visible sun, light bouncing between
    // matte surfaces, fog lit by the lamps.
    return
        "[render]\nmax_depth = 8\nepsilon = 0.0001\n"
        "[camera]\nlook_from = 0 1.5 6\nlook_at = 0 0 0\nup = 0 1 0\nfov = 40\naperture = 0.05\nfocus_distance = 6\n"
        "[sky]\nred = 0.2 + 0.3 * max(y, 0)\ngreen = 0.3 + 0.2 * max(y, 0)\nblue = 0.5 + 0.4 * smoothstep(-0.2, 0.6, y)\n"
        "sun_direction = 0.3 1 0.4\nsun_color = 1 0.9 0.8\nsun_glow = 5\nsun_size = 400\n"
        "[lighting]\nsun = 2\nsun_softness = 1.5\nbounces = 2\nbounce_limit = 3\n"
        "[fog]\ndensity = 0.03\nheight = 3\ncolor = 0.8 0.85 0.9\nanisotropy = 0.6\nrange = 60\n"
        "[material white]\ntype = diffuse\ncolor = 0.8 0.8 0.8\n"
        "[material car]\ntype = paint\ncolor = 0.6 0.1 0.1\nshine = 0.06\nfresnel = 0.8\nspecular = 0.4\nflakes = 0.5\n"
        "[material wet]\ntype = paint\ncolor = 0.3 0.3 0.32\nshine = 0.04\nroughness = 0.3\n"
        "bump = 0.002 * noise(8 * x, 0.3, 8 * z)\nbump_step = 0.001\n"
        "[material chrome]\ntype = metal\ncolor = 0.9 0.9 0.85\n"
        "[material brushed]\ntype = metal\ncolor = 0.8 0.7 0.5\nroughness = 0.4\n"
        "[material pane]\ntype = thin_glass\ncolor = 0.8 0.9 0.85\n"
        "[material crystal]\ntype = glass\ncolor = 0.95 0.95 1\nior = 1.5\n"
        "[material glow]\ntype = light\ncolor = 3 2 1\n"
        "[motion slide]\nshift = 0.3 0 0\n"
        "[plane floor]\ny = -1\nhalf_size = 12\nmaterial = wet\n"
        "[ellipsoid ball]\ncenter = -1.6 0 0\nradii = 1 1 1\nmaterial = car\n"
        "[ellipsoid mirror]\ncenter = 0.4 -0.4 -1\nradii = 0.6 0.6 0.6\nmaterial = chrome\n"
        "[ellipsoid marble]\ncenter = 0.3 -0.6 1.6\nradii = 0.4 0.4 0.4\nmaterial = crystal\n"
        "[box crate]\nmin = 1.2 -1 -0.6\nmax = 2.2 0 0.4\nmaterial = brushed\nmotion = slide\n"
        "[box window]\nmin = -0.6 -1 2.6\nmax = 1.4 0.4 2.65\nmaterial = pane\n"
        "[box wall]\nmin = -4 -1 -3\nmax = 4 2 -2.8\nmaterial = white\n"
        "[ellipsoid bulb]\ncenter = -0.6 -0.8 1.2\nradii = 0.15 0.15 0.15\nmaterial = glow\n"
        "[light spot]\nposition = 3 2.5 2\ndirection = -1 -1 -0.6\ncone = 25\ncone_softness = 6\nintensity = 30\n"
        "color = 0.6 0.8 1\nradius = 0.1\n"
        "[light bulb]\nposition = -2.5 1.5 2.5\nintensity = 6\ncolor = 1 1 0.8\nradius = 0.05\n";
}

}  // namespace

TEST_CASE("The tracer on the tables finds the direct light of the engine", "[gpu][light]") {
    // Matte surfaces only and no bounces: nothing but the light of the sun and of the
    // lamps, with their shadows. Above, out of sight, a tinted pane.
    const std::string scene =
        "[render]\nmax_depth = 8\nepsilon = 0.0001\n"
        "[camera]\nlook_from = 0 1.5 6\nlook_at = 0 0 0\nup = 0 1 0\nfov = 40\naperture = 0.05\nfocus_distance = 6\n"
        "[sky]\nred = 0\ngreen = 0\nblue = 0\nsun_direction = 0.3 1 0.4\nsun_color = 1 0.9 0.8\nsun_glow = 0\nsun_size = 3000\n"
        "[lighting]\nsun = 2\nsun_softness = 1.5\nbounces = 0\n"
        "[material white]\ntype = diffuse\ncolor = 0.8 0.8 0.8\n"
        "[material shiny]\ntype = diffuse\ncolor = 0.7 0.2 0.2\ntexture = 0.6 + 0.4 * noise(5 * x, 5 * y, 5 * z)\n"
        "specular = 0.5\nspecular_power = 30\nflakes = 0.8\nflake_size = 0.01\nflake_color = 1 0.9 0.6\n"
        "bump = 0.004 * noise(9 * x, 9 * y, 9 * z)\nbump_step = 0.001\n"
        "[material varnished]\ntype = diffuse\ncolor = 0.2 0.5 0.3\nspecular = 0.3\n"
        "[material tint]\ntype = thin_glass\ncolor = 0.9 0.5 0.4\n"
        "[material glow]\ntype = light\ncolor = 3 2 1\n"
        "[motion slide]\nshift = 0.5 0 0\nspin = 25\naxis = 0 1 0\n"
        "[plane floor]\ny = -1\nhalf_size = 12\nmaterial = white\n"
        "[ellipsoid ball]\ncenter = -1.2 0 0\nradii = 1 1 1\nmaterial = shiny\n"
        "[box crate]\nmin = 0.6 -1 -0.6\nmax = 1.8 0.2 0.6\nmaterial = varnished\nmotion = slide\n"
        "[box pane]\nmin = -0.8 4 -1\nmax = 2.5 4.05 2\nmaterial = tint\n"
        "[ellipsoid bulb]\ncenter = 0.2 -0.8 1.5\nradii = 0.15 0.15 0.15\nmaterial = glow\n"
        "[cylinder ghost]\nfrom = 0 -1 1\nto = 0 3 1\nradius = 0.2\nmaterial = white\nshadow = no\n"
        "[light spot]\nposition = 3 2.5 2\ndirection = -1 -1 -0.6\ncone = 25\ncone_softness = 6\nintensity = 30\n"
        "color = 0.6 0.8 1\nradius = 0.1\ncut_above = -20\ncut_softness = 4\n"
        "[light bulb]\nposition = -2.5 1.5 2.5\nintensity = 6\ncolor = 1 1 0.8\nradius = 0.05\nmotion = drift\n"
        "[motion drift]\nshift = 0 0.3 0\n";
    Color ratio;
    int lit = 0;
    const double differ = compare_tracers(scene, 96, 64, 4, ratio, lit);
    CHECK(lit > 96 * 64 * 4 / 3);
    CHECK(differ < 0.005);  // edges of the objects and of the shadows
    for (int k = 0; k < 3; ++k) CHECK_THAT(ratio[k], WithinAbs(1, 0.002));
}

TEST_CASE("The tracer on the tables follows reflections, glass, bounces and fog as the engine", "[gpu][light]") {
    const std::string scene = scene_with_everything();
    Color ratio;
    int lit = 0;
    const double differ = compare_tracers(scene, 96, 64, 4, ratio, lit);
    CHECK(lit > 96 * 64 * 4 * 9 / 10);
    // More rays in a chain, more chances that a rounding sends one elsewhere: the samples
    // may differ more often, the light as a whole must not.
    CHECK(differ < 0.005);
    for (int k = 0; k < 3; ++k) CHECK_THAT(ratio[k], WithinAbs(1, 0.002));
}

TEST_CASE("The tracer on the tables chooses the lamps as the engine", "[gpu][light]") {
    // Eight more lamps, and two shadow rays on average for each point: the lamps are drawn
    // with the same random numbers on both sides.
    std::string scene = scene_with_everything();
    for (int k = 0; k < 8; ++k)
        scene += "[light extra" + std::to_string(k) + "]\nposition = " + std::to_string(-4 + k) + " " +
                 std::to_string(0.5 + 0.3 * (k % 3)) + " " + std::to_string(k % 2 == 0 ? 1.5 : -1.5) +
                 "\nintensity = " + std::to_string(1 + k) + "\ncolor = 1 0.8 0.6\nradius = 0.05\n";
    scene.replace(scene.find("bounce_limit = 3\n"), 17, "bounce_limit = 3\nlamp_rays = 2\n");
    Color ratio;
    int lit = 0;
    const double differ = compare_tracers(scene, 96, 64, 4, ratio, lit);
    CHECK(lit > 96 * 64 * 4 * 9 / 10);
    // A rounding may now also change which lamps are tested: a little more room.
    CHECK(differ < 0.01);
    for (int k = 0; k < 3; ++k) CHECK_THAT(ratio[k], WithinAbs(1, 0.005));
}

TEST_CASE("The sums of the samples give the picture and the guides of the engine", "[gpu][light]") {
    const int width = 64, height = 40, samples = 9;
    const Config config = load_text(scene_with_everything());
    std::size_t triangles = 0;
    const World world = build_world(config, triangles);
    const Camera camera(config.get("camera"), width, height);
    std::ostringstream progress;
    const RenderResult expected = render_image(world, camera, width, height, samples, true, 2, progress);

    const gpu::Tables tables = gpu::flatten(world);
    // The stacks of the shaders are as deep as the deepest tree.
    CHECK(gpu::tree_depth(tables) > 2);
    CHECK(gpu::tree_depth(tables) < static_cast<std::uint32_t>(gpu::kStackSize));
    gpu::View view = gpu::make_view(camera, width, height, samples, world.settings.epsilon);
    std::vector<gpu::Sums> sums(static_cast<std::size_t>(width) * height);
    for (std::uint32_t s = 0; s < static_cast<std::uint32_t>(samples); ++s) {
        view.sample = s;
        for (std::uint32_t j = 0; j < static_cast<std::uint32_t>(height); ++j)
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(width); ++i) {
                Rng rng{0};
                const gpu::Ray ray = gpu::camera_ray(view, i, j, rng);
                gpu::Seen seen;
                const gpu::Light light = gpu::trace(tables, ray, rng, &seen);
                gpu::add_sample(sums[std::size_t{j} * width + i], light, seen);
            }
    }
    const RenderResult found = gpu::to_picture(sums, width, height, samples);

    int surfaces = 0, other_kind = 0, other_guide = 0, other_light = 0, other_noise = 0;
    for (std::size_t p = 0; p < sums.size(); ++p) {
        const Guide& e = expected.guides[p];
        const Guide& f = found.guides[p];
        if (e.surface != f.surface) {
            ++other_kind;
            continue;
        }
        if ((found.image[p] - expected.image[p]).length() > 0.002 + 0.02 * expected.image[p].length()) ++other_light;
        if (std::abs(found.variance[p] - expected.variance[p]) > 1e-6 + 0.05 * expected.variance[p]) ++other_noise;
        if (!e.surface) continue;
        ++surfaces;
        if ((f.albedo - e.albedo).length() > 0.01 || (f.normal - e.normal).length() > 0.01 ||
            (f.position - e.position).length() > 0.01 || std::abs(f.depth - e.depth) > 0.01)
            ++other_guide;
    }
    const int pixels = width * height;
    CHECK(surfaces > pixels / 2);
    CHECK(surfaces < pixels);   // the light bulb and the sky are no surface
    CHECK(other_kind < pixels / 200);
    CHECK(other_guide < pixels / 100);
    CHECK(other_light < pixels / 50);
    CHECK(other_noise < pixels / 50);
}

TEST_CASE("Formulas are written out in the shading language", "[gpu][formula]") {
    using expr::Op;
    auto instr = [](Op op, std::uint32_t arg = 0) { return gpu::Instr{static_cast<std::uint32_t>(op), arg}; };
    auto constant = [&](float value) { return instr(Op::Const, std::bit_cast<std::uint32_t>(value)); };

    // slot 3 = -2 * x + 3; slot 4 = min(slot 3, y) < 0.5
    gpu::Tables tables;
    tables.code = {constant(-2), instr(Op::Load, 0), instr(Op::Mul), constant(3), instr(Op::Add), instr(Op::Store, 3),
                   instr(Op::Load, 3), instr(Op::Load, 1), instr(Op::Builtin, expr::kMin), constant(0.5f), instr(Op::Lt),
                   instr(Op::Store, 4)};
    tables.programs = {{0, 12, 3, 5}};
    const std::string text = gpu::formulas_to_wgsl(tables);
    using Catch::Matchers::ContainsSubstring;
    CHECK_THAT(text, ContainsSubstring("fn formula_0(p: vec3f) -> vec3f {"));
    CHECK_THAT(text, ContainsSubstring("var s0 = p.x;"));
    CHECK_THAT(text, ContainsSubstring("let t0 = (-2.0);"));
    CHECK_THAT(text, ContainsSubstring("let t2 = (t0 * t1);"));
    CHECK_THAT(text, ContainsSubstring("s3 = t4;"));
    CHECK_THAT(text, ContainsSubstring("let t7 = min(t5, t6);"));
    CHECK_THAT(text, ContainsSubstring("let t9 = truth(t7 < t8);"));
    CHECK_THAT(text, ContainsSubstring("return vec3f(s3, s4, s5);"));
    CHECK_THAT(text, ContainsSubstring("case 0u { return formula_0(p); }"));

    // A formula that takes more values than it has is refused.
    tables.code = {constant(1), instr(Op::Add)};
    tables.programs = {{0, 2, 3, 4}};
    CHECK_THROWS_AS(gpu::formulas_to_wgsl(tables), std::runtime_error);
    tables.code = {constant(1), instr(Op::Store, 9)};
    CHECK_THROWS_AS(gpu::formulas_to_wgsl(tables), std::runtime_error);

    // Every formula of a real scene goes through, one function each.
    std::size_t triangles = 0;
    const World world = build_world(load_text(kRegionScene), triangles);
    const gpu::Tables scene = gpu::flatten(world);
    const std::string all = gpu::formulas_to_wgsl(scene);
    for (std::size_t i = 0; i < scene.programs.size(); ++i)
        CHECK_THAT(all, ContainsSubstring("fn formula_" + std::to_string(i) + "(p: vec3f)"));
    CHECK_THAT(all, ContainsSubstring("fbm3("));
    CHECK_THAT(all, ContainsSubstring("spline(0u, "));
    CHECK_THAT(all, ContainsSubstring("smooth_step("));
}
