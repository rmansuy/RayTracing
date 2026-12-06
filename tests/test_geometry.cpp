// Triangle meshes, BVH, basic shapes and moving objects.

#include <catch_amalgamated.hpp>

#include <numbers>
#include <random>
#include <utility>
#include <vector>

#include "geometry/mesh.h"
#include "geometry/mesh_builders.h"
#include "geometry/objects.h"
#include "geometry/shapes.h"

using Catch::Matchers::WithinAbs;

namespace {

double uniform(std::mt19937& rng, double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
}

Vec3 random_unit(std::mt19937& rng) {
    while (true) {
        const Vec3 v{uniform(rng, -1, 1), uniform(rng, -1, 1), uniform(rng, -1, 1)};
        if (v.length_squared() > 0.01 && v.length_squared() <= 1) return unit_vector(v);
    }
}

// Möller-Trumbore, written independently of the mesh code: reference for the BVH.
std::optional<double> hit_triangle(const Ray& r, const Point3& a, const Point3& b, const Point3& c) {
    const Vec3 e1 = b - a, e2 = c - a, p = cross(r.direction, e2);
    const double det = dot(e1, p);
    if (std::abs(det) < 1e-12) return std::nullopt;
    const Vec3 s = r.origin - a;
    const double u = dot(s, p) / det;
    if (u < 0 || u > 1) return std::nullopt;
    const Vec3 q = cross(s, e1);
    const double v = dot(r.direction, q) / det;
    if (v < 0 || u + v > 1) return std::nullopt;
    return dot(e2, q) / det;
}

}  // namespace

TEST_CASE("A single triangle is hit where expected", "[mesh]") {
    Mesh mesh;
    Materials materials;
    materials.list.resize(1);
    const int m = 0;
    mesh.add_triangle(mesh.add_vertex({0, 0, 0}), mesh.add_vertex({1, 0, 0}), mesh.add_vertex({0, 1, 0}), m, false);
    mesh.finalize();

    const auto hit = mesh.intersect(Ray{{0.2, 0.2, 5}, {0, 0, -1}}, 1e-3, 1e9, materials);
    REQUIRE(hit);
    CHECK_THAT(hit->t, WithinAbs(5, 1e-12));
    CHECK_THAT(hit->point.z, WithinAbs(0, 1e-12));
    CHECK_THAT(hit->normal.z, WithinAbs(1, 1e-12));  // faces the incoming ray

    CHECK_FALSE(mesh.intersect(Ray{{0.8, 0.8, 5}, {0, 0, -1}}, 1e-3, 1e9, materials));  // outside the triangle
    CHECK_FALSE(mesh.intersect(Ray{{0.2, 0.2, 5}, {0, 0, 1}}, 1e-3, 1e9, materials));   // behind the ray
    CHECK_FALSE(mesh.intersect(Ray{{0.2, 0.2, 5}, {0, 0, -1}}, 1e-3, 4, materials));    // farther than t_max
}

TEST_CASE("The BVH finds the same closest hit as testing every triangle", "[mesh][bvh]") {
    std::mt19937 rng(42);
    Mesh mesh;
    Materials materials;
    materials.list.resize(1);
    const int m = 0;
    std::vector<std::array<Point3, 3>> triangles;
    for (int i = 0; i < 3000; ++i) {
        const Point3 center{uniform(rng, -10, 10), uniform(rng, -10, 10), uniform(rng, -10, 10)};
        std::array<Point3, 3> t;
        for (Point3& p : t) p = center + uniform(rng, 0.05, 0.8) * random_unit(rng);
        triangles.push_back(t);
        mesh.add_triangle(mesh.add_vertex(t[0]), mesh.add_vertex(t[1]), mesh.add_vertex(t[2]), m, false);
    }
    mesh.finalize();

    int hits = 0;
    for (int i = 0; i < 2000; ++i) {
        const Ray r{{uniform(rng, -12, 12), uniform(rng, -12, 12), uniform(rng, -12, 12)}, random_unit(rng)};
        double best = 1e9;
        for (const auto& t : triangles) {
            const auto d = hit_triangle(r, t[0], t[1], t[2]);
            if (d && *d > 1e-3 && *d < best) best = *d;
        }
        const auto hit = mesh.intersect(r, 1e-3, 1e9, materials);
        if (best < 1e9) {
            ++hits;
            REQUIRE(hit);
            REQUIRE_THAT(hit->t, WithinAbs(best, 1e-9));
        } else {
            REQUIRE_FALSE(hit);
        }
    }
    CHECK(hits > 200);  // the test really exercised hits, not only misses
}

TEST_CASE("Opaque objects block the light, glass tints it", "[mesh]") {
    Mesh mesh;
    Material glass;
    glass.type = Material::Type::ThinGlass;
    glass.albedo = {0.5, 0.8, 1.0};
    Materials materials;
    materials.list = {Material{}, glass};
    const int opaque = 0, tinted = 1;
    add_box(mesh, {-1, -1, 4}, {1, 1, 4.1}, {}, tinted);
    add_box(mesh, {-1, -1, 10}, {1, 1, 10.1}, {}, opaque);
    mesh.finalize();

    const Ray r{{0, 0, 0}, {0, 0, 1}};
    const Color through_glass = mesh.transmittance(r, 1e-3, 8, materials);
    CHECK(through_glass.x < 1);
    CHECK(through_glass.z > through_glass.x);  // blue glass lets more blue through
    CHECK(mesh.transmittance(r, 1e-3, 20, materials).x == 0);
    CHECK(mesh.transmittance(Ray{{5, 5, 0}, {0, 0, 1}}, 1e-3, 20, materials).x == 1);  // nothing in the way
}

TEST_CASE("Basic shapes are closed and their normals point outwards", "[shapes]") {
    Mesh mesh;
    Materials materials;
    materials.list.resize(1);
    const int m = 0;
    add_ellipsoid(mesh, {0, 0, 0}, {1, 2, 1}, {}, m, -1, 24, 12);
    mesh.finalize();

    std::mt19937 rng(7);
    for (int i = 0; i < 500; ++i) {
        // From inside, every direction hits the surface exactly once, from its back side.
        const Ray r{{0, 0, 0}, random_unit(rng)};
        const auto hit = mesh.intersect(r, 1e-6, 1e9, materials);
        REQUIRE(hit);
        CHECK_FALSE(hit->front_face);
        const Ray out{hit->point + 1e-6 * r.direction, r.direction};
        CHECK_FALSE(mesh.intersect(out, 1e-6, 1e9, materials));
    }
    // From outside, the ray meets the outer side.
    const auto hit = mesh.intersect(Ray{{5, 0, 0}, {-1, 0, 0}}, 1e-6, 1e9, materials);
    REQUIRE(hit);
    CHECK(hit->front_face);
    CHECK_THAT(hit->point.x, WithinAbs(1, 1e-9));
}

TEST_CASE("Placed copies: offset, rotation and mirror", "[shapes]") {
    const Transform turned = Transform::make({10, 0, 0}, std::numbers::pi / 2, false);
    const Point3 p = turned.to_world({1, 0, 0});  // the front (+X) turns towards -Z
    CHECK_THAT(p.x, WithinAbs(10, 1e-12));
    CHECK_THAT(p.z, WithinAbs(-1, 1e-12));
    const Point3 back = turned.to_local(p);
    CHECK_THAT(back.x, WithinAbs(1, 1e-12));
    CHECK_THAT(back.z, WithinAbs(0, 1e-12));

    const Transform mirrored = Transform::make({0, 0, 2}, 0, false).mirror_image();
    const Point3 q = mirrored.to_world({0, 0, 1});
    CHECK_THAT(q.z, WithinAbs(-3, 1e-12));
    CHECK_THAT(mirrored.to_local(q).z, WithinAbs(1, 1e-12));

    // A mirrored box is still closed with outward normals (winding flipped back).
    Mesh mesh;
    Materials materials;
    materials.list.resize(1);
    const int m = 0;
    add_box(mesh, {-1, -1, -1}, {1, 1, 1}, mirrored, m);
    mesh.finalize();
    const auto hit = mesh.intersect(Ray{{0, 0, -10}, {0, 0, 1}}, 1e-6, 1e9, materials);
    REQUIRE(hit);
    CHECK(hit->front_face);
    CHECK_THAT(hit->point.z, WithinAbs(-3, 1e-12));  // the copy spans z = -3 .. -1
}

TEST_CASE("Motion: going to rest and back is the identity", "[motion]") {
    Motion motion;
    motion.shift = {-1, 0, 0.2};
    motion.angle = 1.3;
    motion.axis = unit_vector({0.2, 0.1, 1});
    motion.center = {1, 0.3, -0.5};
    std::mt19937 rng(3);
    for (int i = 0; i < 100; ++i) {
        const double time = uniform(rng, -0.5, 0.5);
        const Vec3 v = random_unit(rng);
        const Vec3 back = motion.direction_to_world(motion.direction_to_rest(v, time), time);
        CHECK_THAT((back - v).length(), WithinAbs(0, 1e-12));
    }
    const Point3 p{2, 1, 0};
    CHECK_THAT((motion.to_rest(p, 0) - p).length(), WithinAbs(0, 1e-12));  // at rest in the middle of the exposure
}

TEST_CASE("A moving object is hit where it is at the ray's time", "[motion]") {
    Scene scene;
    scene.materials.list.resize(1);
    Part box;
    add_box(box.mesh, {-0.5, -0.5, -0.5}, {0.5, 0.5, 0.5}, {}, 0);
    box.mesh.finalize();
    box.motion.shift = {4, 0, 0};  // slides 4 m during the exposure
    box.moving = true;
    scene.parts.push_back(std::move(box));

    const Ray at_start{{-2, 0, 5}, {0, 0, -1}, -0.5};  // the box is then around x = -2
    const Ray at_end{{-2, 0, 5}, {0, 0, -1}, 0.5};     // ...and around x = +2
    const auto hit = closest_hit(scene, at_start, 1e-6);
    REQUIRE(hit);
    CHECK_THAT(hit->point.x, WithinAbs(-2, 1e-12));
    CHECK_THAT(hit->local.x, WithinAbs(0, 1e-12));  // the material sees the box at rest
    CHECK(hit->material == 0);
    CHECK_FALSE(closest_hit(scene, at_end, 1e-6));
    // Its shadow moves with it, unless it is told to cast none.
    CHECK(transmittance(scene, at_start, 1e-6, 1e9).x == 0);
    CHECK(transmittance(scene, at_end, 1e-6, 1e9).x == 1);
    scene.parts[0].shadow = false;
    CHECK(transmittance(scene, at_start, 1e-6, 1e9).x == 1);
}
