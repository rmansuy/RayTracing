// The scene as tables for the graphics processor, checked here without one: walking the
// tables must find what the engine finds.

#include <catch_amalgamated.hpp>

#include <cmath>
#include <cstdint>
#include <utility>

#include "core/sampling.h"
#include "geometry/mesh_builders.h"
#include "geometry/objects.h"
#include "gpu/tables.h"
#include "helpers.h"
#include "render/camera.h"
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
                const double du = (s % 4 + random_double(rng)) / 4, dv = (s / 4 + random_double(rng)) / 4;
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
