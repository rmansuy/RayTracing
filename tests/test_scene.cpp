// Scene building: every kind of object, regions, copies, repetitions, motions, materials.

#include <catch_amalgamated.hpp>

#include <optional>
#include <string>

#include "helpers.h"
#include "render/world.h"
#include "scene/scene_loader.h"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;

namespace {

const std::string kMaterials =
    "[material white]\ntype = diffuse\ncolor = 0.8 0.8 0.8\n"
    "[material red]\ntype = diffuse\ncolor = 0.8 0.1 0.1\n";

World world_of(const std::string& objects) {
    std::size_t triangles = 0;
    return build_world(load_text(kMinimalScene + kMaterials + objects), triangles);
}

std::optional<Hit> shoot(const World& world, const Point3& from, const Vec3& dir, double time = 0) {
    return closest_hit(world, Ray{from, dir, time});
}

// Distance to the first object along the ray, or -1 if nothing is hit.
double distance(const World& world, const Point3& from, const Vec3& dir, double time = 0) {
    const auto hit = shoot(world, from, dir, time);
    return hit ? hit->t : -1;
}

void expect_error(const std::string& objects, const std::string& message) {
    const std::string scene = kMinimalScene + kMaterials + objects;
    std::size_t triangles = 0;
    CHECK_THROWS_WITH(build_world(load_text(scene), triangles), ContainsSubstring(message));
}

}  // namespace

TEST_CASE("Every kind of object is built where the scene file puts it", "[scene]") {
    SECTION("box") {
        const World w = world_of("[box b]\nmin = -1 -1 -1\nmax = 1 1 1\nmaterial = white\n");
        CHECK_THAT(distance(w, {0, 0, 5}, {0, 0, -1}), WithinAbs(4, 1e-9));
        CHECK_THAT(distance(w, {0, 5, 0}, {0, -1, 0}), WithinAbs(4, 1e-9));
        CHECK(distance(w, {2, 0, 5}, {0, 0, -1}) < 0);
    }
    SECTION("plane") {
        const World w = world_of("[plane floor]\ny = -2\nhalf_size = 10\nmaterial = white\n");
        CHECK_THAT(distance(w, {3, 0, 3}, {0, -1, 0}), WithinAbs(2, 1e-9));
        CHECK(distance(w, {11, 0, 0}, {0, -1, 0}) < 0);
    }
    SECTION("torus: hit on the ring, not in its hole") {
        const World w = world_of(
            "[torus t]\ncenter = 0 0 0\naxis_u = 1 0 0\naxis_v = 0 1 0\nmajor_radius = 1\nminor_radius = 0.25\n"
            "material = white\n");
        CHECK(distance(w, {0, 0, 5}, {0, 0, -1}) < 0);
        CHECK_THAT(distance(w, {1, 0, 5}, {0, 0, -1}), WithinAbs(4.75, 0.02));
    }
    SECTION("cylinder: side and caps") {
        const World w = world_of("[cylinder c]\nfrom = 0 -1 0\nto = 0 1 0\nradius = 0.5\nmaterial = white\n");
        CHECK_THAT(distance(w, {0, 0, 5}, {0, 0, -1}), WithinAbs(4.5, 0.01));
        CHECK_THAT(distance(w, {0.2, 5, 0}, {0, -1, 0}), WithinAbs(4, 1e-9));
        CHECK_THAT(distance(w, {0.2, -5, 0}, {0, 1, 0}), WithinAbs(4, 1e-9));
        CHECK(distance(w, {0, 2, 5}, {0, 0, -1}) < 0);
    }
    SECTION("cylinder along z") {
        const World w = world_of("[cylinder c]\nfrom = 0 0 -1\nto = 0 0 1\nradius = 0.5\nmaterial = white\n");
        CHECK_THAT(distance(w, {0, 0, 5}, {0, 0, -1}), WithinAbs(4, 1e-9));
    }
    SECTION("parametric surface") {
        const World w = world_of(
            "[surface s]\nu = -1 1 3\nv = -1 1 3\nlet h = 0.5\nx = u\ny = h\nz = v\nsmooth = no\nmaterial = white\n");
        CHECK_THAT(distance(w, {0.3, 5, 0.2}, {0, -1, 0}), WithinAbs(4.5, 1e-9));
        CHECK(distance(w, {2, 5, 0}, {0, -1, 0}) < 0);
    }
    SECTION("parametric surface closed around u") {
        const World w = world_of(
            "[surface tube]\nu = 0 2*pi 32\nv = -1 1 2\nwrap_u = yes\nx = cos(u)\ny = v\nz = sin(u)\nmaterial = white\n");
        CHECK_THAT(distance(w, {0, 0, 5}, {0, 0, -1}), WithinAbs(4, 0.01));
        CHECK_THAT(distance(w, {0, 0, 0}, {1, 0, 0}), WithinAbs(1, 0.01));  // closed: hit from inside too
    }
}

TEST_CASE("Regions change the material or cut holes", "[scene]") {
    const World w = world_of(
        "[box b]\nmin = -1 -1 -1\nmax = 1 1 1\nmaterial = white\nregions = top side\n"
        "[region top]\nwhen = y > 0.99\nmaterial = hole\n"
        "[region side]\nlet edge = 0.99\nwhen = x > edge\nmaterial = red\n");
    // Through the hole in the top, down to the inside of the bottom face.
    const auto down = shoot(w, {0, 5, 0}, {0, -1, 0});
    REQUIRE(down);
    CHECK_THAT(down->t, WithinAbs(6, 1e-9));
    CHECK_FALSE(down->front_face);
    const auto side = shoot(w, {5, 0, 0}, {-1, 0, 0});
    REQUIRE(side);
    CHECK_THAT(w.objects.materials[side->material].albedo.y, WithinAbs(0.1, 1e-12));
    const auto front = shoot(w, {0, 0, 5}, {0, 0, -1});
    REQUIRE(front);
    CHECK_THAT(w.objects.materials[front->material].albedo.y, WithinAbs(0.8, 1e-12));
}

TEST_CASE("Copies, mirror images and repetitions", "[scene]") {
    SECTION("named list of copies") {
        const World w = world_of(
            "[copies pair]\n2 0 0\n-2 0 0\n"
            "[ellipsoid ball]\ncenter = 0 0 0\nradii = 0.5 0.5 0.5\nmaterial = white\ncopies = pair\n");
        CHECK(distance(w, {2, 0, 5}, {0, 0, -1}) > 0);
        CHECK(distance(w, {-2, 0, 5}, {0, 0, -1}) > 0);
        CHECK(distance(w, {0, 0, 5}, {0, 0, -1}) < 0);
    }
    SECTION("copies written in the object, turned, and mirrored") {
        // A long box along x, turned by 90 degrees: it then lies along z.
        const World w = world_of(
            "[box long]\nmin = -2 -0.1 -0.1\nmax = 2 0.1 0.1\nmaterial = white\nmirror = yes\n0 0 5 90\n");
        CHECK_THAT(distance(w, {0, 5, 6.5}, {0, -1, 0}), WithinAbs(4.9, 1e-9));
        CHECK(distance(w, {1.5, 5, 5}, {0, -1, 0}) < 0);
        CHECK_THAT(distance(w, {0, 5, -6.5}, {0, -1, 0}), WithinAbs(4.9, 1e-9));  // mirror image
    }
    SECTION("mirror asked by the list of copies") {
        const World w = world_of(
            "[copies side]\nmirror = yes\n0 0 3\n"
            "[ellipsoid ball]\ncenter = 0 0 0\nradii = 0.5 0.5 0.5\nmaterial = white\ncopies = side\n");
        CHECK(distance(w, {0, 5, 3}, {0, -1, 0}) > 0);
        CHECK(distance(w, {0, 5, -3}, {0, -1, 0}) > 0);
    }
    SECTION("repeat") {
        const World w = world_of(
            "[ellipsoid ball]\nrepeat = k 3\ncenter = 3*k 0 0\nradii = 0.5 0.5 0.5\nmaterial = white\n");
        for (double x : {0.0, 3.0, 6.0}) CHECK(distance(w, {x, 5, 0}, {0, -1, 0}) > 0);
        CHECK(distance(w, {9, 5, 0}, {0, -1, 0}) < 0);
    }
}

TEST_CASE("Objects with a motion are seen where they are at the ray's time", "[scene][motion]") {
    SECTION("slide") {
        const World w = world_of(
            "[motion slide]\nshift = 2 0 0\n"
            "[box b]\nmin = -0.5 -0.5 -0.5\nmax = 0.5 0.5 0.5\nmaterial = white\nmotion = slide\n");
        CHECK(distance(w, {1, 0, 5}, {0, 0, -1}, 0.5) > 0);
        CHECK(distance(w, {1, 0, 5}, {0, 0, -1}, -0.5) < 0);
        CHECK(distance(w, {-1, 0, 5}, {0, 0, -1}, -0.5) > 0);
    }
    SECTION("spin around each copy") {
        // A thin bar along x, turning by 90 degrees around z during the exposure.
        const World w = world_of(
            "[motion turn]\nspin = 90\nspin_axis = 0 0 1\n"
            "[box bar]\nmin = -1 -0.05 -0.05\nmax = 1 0.05 0.05\nmaterial = white\nmotion = turn\n"
            "4 0 0\n-4 0 0\n");
        CHECK(distance(w, {4.8, 0, 5}, {0, 0, -1}, 0) > 0);
        CHECK(distance(w, {4.8, 0, 5}, {0, 0, -1}, 0.5) < 0);   // turned by 45 degrees
        CHECK(distance(w, {4, 0.8, 5}, {0, 0, -1}, 0) < 0);
        CHECK(distance(w, {-4, 0, 5}, {0, 0, -1}, 0.3) > 0);    // each copy turns around itself
    }
}

TEST_CASE("Materials of every type", "[scene][material]") {
    const Config config = load_text(
        kMinimalScene +
        "[material pane]\ntype = thin_glass\ncolor = 0.9 0.9 0.9\nior = 1.4\n"
        "[material neon]\ntype = light\ncolor = 4 2 1\n"
        "[material bumpy]\ntype = diffuse\ncolor = 0.5 0.5 0.5\nbump = 0.01 * sin(x * 50)\nbump_step = 0.001\n"
        "[material glitter]\ntype = paint\ncolor = 0.2 0.2 0.2\nshine = 0.1\nflakes = 0.5\nflake_color = 1 0.9 0.8\n");
    const auto lib = config.shared_library();
    const Material pane = load_material(config.get("material", "pane"), lib);
    CHECK(pane.type == Material::Type::ThinGlass);
    CHECK(pane.ior == 1.4);
    CHECK(pane.lets_light_through());
    const Material neon = load_material(config.get("material", "neon"), lib);
    CHECK(neon.type == Material::Type::Light);
    CHECK(neon.lets_light_through());
    const Material bumpy = load_material(config.get("material", "bumpy"), lib);
    REQUIRE(bumpy.bump);
    CHECK(bumpy.bump_step == 0.001);
    CHECK_FALSE(bumpy.lets_light_through());
    // The relief tilts the normal along x, and never away from the viewer.
    const Vec3 n = bumpy.bumped_normal({0.01, 0, 0}, {0, 1, 0}, {0, -1, 0}, *lib->tables());
    CHECK(std::abs(n.x) > 0.1);
    CHECK(n.y > 0);
    CHECK_THAT(n.length(), WithinAbs(1, 1e-12));
    const Material glitter = load_material(config.get("material", "glitter"), lib);
    CHECK(glitter.flakes == 0.5);
    CHECK(glitter.flake_color.y == 0.9);
}

TEST_CASE("Scene errors name the place of the mistake", "[scene][errors]") {
    expect_error("[material odd]\ntype = velvet\ncolor = 1 1 1\n", "unknown material type 'velvet'");
    expect_error("[material b]\ntype = diffuse\ncolor = 1 1 1\nbump = x\nbump_step = 0\n", "'bump_step' must be positive");
    expect_error("[box b]\nmin = 0 0 0\nmax = 1 1 1\nmaterial = gold\n", "unknown material 'gold'");
    expect_error("[box b]\nmin = 0 0 0\nmax = 1 1 1\nmaterial = white\nregions = nowhere\n", "unknown region 'nowhere'");
    expect_error("[box b]\nmin = 0 0 0\nmax = 1 1 1\nmaterial = white\ncopies = nobody\n", "unknown list of copies 'nobody'");
    expect_error("[box b]\nmin = 0 0 0\nmax = 1 1 1\nmaterial = white\n1 2\n", "each copy must be");
    expect_error("[box b]\nmin = 0 0 0\nmax = 1 1 1\nmaterial = white\n1 2 3 4 twice\n", "each copy must be");
    expect_error("[box b]\nrepeat = k\nmin = 0 0 0\nmax = 1 1 1\nmaterial = white\n", "'repeat' expects a name and a count");
    expect_error("[box b]\nrepeat = k 2.5\nmin = 0 0 0\nmax = 1 1 1\nmaterial = white\n", "must be a whole number");
    expect_error("[surface s]\nu = 0 1 1\nv = 0 1 3\nx = u\ny = 0\nz = v\nmaterial = white\n", "count of at least 2");
    expect_error("[box b]\nmin = 0 0 0\nmax = 1 1 1\nmaterial = white\nmotion = dance\n", "unknown motion 'dance'");
    expect_error("[motion m]\nspin = 10\nspin_axis = 0 0 0\n[box b]\nmin = 0 0 0\nmax = 1 1 1\nmaterial = white\nmotion = m\n",
                 "'spin_axis' cannot be 0 0 0");
}
