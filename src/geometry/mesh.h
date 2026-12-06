#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "core/ray.h"
#include "geometry/material.h"
#include "geometry/shapes.h"

// Axis-aligned bounding box, used by the BVH.
struct AABB {
    Vec3 lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity()};
    Vec3 hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity()};

    void grow(const Vec3& p) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    void grow(const AABB& b) {
        lo = {std::min(lo.x, b.lo.x), std::min(lo.y, b.lo.y), std::min(lo.z, b.lo.z)};
        hi = {std::max(hi.x, b.hi.x), std::max(hi.y, b.hi.y), std::max(hi.z, b.hi.z)};
    }

    int longest_axis() const {
        const Vec3 e = hi - lo;
        return (e.x >= e.y && e.x >= e.z) ? 0 : (e.y >= e.z ? 1 : 2);
    }

    double area() const {
        const Vec3 e = hi - lo;
        return 2 * (e.x * e.y + e.y * e.z + e.z * e.x);
    }

    // Slab test; `t_enter` receives the distance at which the ray enters the box.
    // Written so that NaN (0 * inf) never shrinks the interval.
    bool hit(const Ray& r, const Vec3& inv_dir, double t_min, double t_max, double& t_enter) const {
        for (int i = 0; i < 3; ++i) {
            double t0 = (lo[i] - r.origin[i]) * inv_dir[i];
            double t1 = (hi[i] - r.origin[i]) * inv_dir[i];
            if (inv_dir[i] < 0) std::swap(t0, t1);
            t_min = t0 > t_min ? t0 : t_min;
            t_max = t1 < t_max ? t1 : t_max;
            if (t_max < t_min) return false;
        }
        t_enter = t_min;
        return true;
    }
};

// Triangle mesh with per-triangle materials, optional smooth (per-vertex) normals,
// and a bounding volume hierarchy (BVH) so that rays only test nearby triangles.
// Triangles sharing their corners, with a tree of boxes (BVH) to find quickly the ones
// a ray may hit. Materials are numbers in the table of materials of the scene.
class Mesh {
public:
    struct Tri {
        int v[3];
        int material;
        int shader;
        bool smooth;
    };

    // A surface with regions (see add_shader).
    struct Shader {
        Transform at;
        int first, count;  // its regions, in shader_regions()
        int fallback;
    };

    struct Node {
        AABB box;
        int left = -1, right = -1;  // children (inner node)
        int start = 0, count = 0;   // range in order() (leaf, count > 0)
    };

    int add_vertex(const Point3& p) {
        positions_.push_back(p);
        return static_cast<int>(positions_.size()) - 1;
    }

    const Point3& vertex(int i) const { return positions_[i]; }

    // A shader picks the material from the exact hit position, so regions (windows, lights,
    // panel lines...) get pixel-accurate outlines independent of the triangle size.
    // Returning -1 makes the surface a hole at that point (wheel arches, openings).
    // `at`: where the copy of the object was put (the regions see the point as it was
    // before the copy was moved, turned or mirrored); `regions`: their numbers, the first
    // one that holds wins; `fallback`: material where none does.
    int add_shader(const Transform& at, const std::vector<int>& regions, int fallback) {
        shaders_.push_back({at, static_cast<int>(shader_regions_.size()), static_cast<int>(regions.size()), fallback});
        shader_regions_.insert(shader_regions_.end(), regions.begin(), regions.end());
        return static_cast<int>(shaders_.size()) - 1;
    }

    // `smooth`: interpolate vertex normals (curved look) instead of using the flat face normal.
    // `shader`: optional shader id (see add_shader) overriding `material`.
    void add_triangle(int a, int b, int c, int material, bool smooth, int shader = -1) {
        tris_.push_back({{a, b, c}, material, shader, smooth});
    }

    std::size_t triangle_count() const { return tris_.size(); }

    // The tables of the mesh, once finalized: the triangles, the tree of boxes (its root
    // is the first node) and the order in which the leaves of the tree list the triangles.
    const std::vector<Tri>& triangles() const { return tris_; }
    const std::vector<Node>& nodes() const { return nodes_; }
    const std::vector<int>& order() const { return order_; }
    const std::vector<Vec3>& normals() const { return normals_; }  // of the corners, for the smooth triangles
    const std::vector<Shader>& shaders() const { return shaders_; }
    const std::vector<int>& shader_regions() const { return shader_regions_; }

    // Call once after all geometry is added: computes smooth normals and builds the BVH.
    void finalize();

    // Closest hit of the ray between t_min and t_max.
    std::optional<Hit> intersect(const Ray& r, double t_min, double t_max, const Materials& materials) const;

    // Share of the light (per color) that gets through along the ray between t_min and
    // t_max: black if something opaque is in the way, tinted by the glass that is crossed.
    Color transmittance(const Ray& r, double t_min, double t_max, const Materials& materials) const;

private:
    static constexpr int kStackSize = 96;

    // Material at the point p of a surface with regions, or -1 for a hole.
    int material_at(const Shader& shader, const Point3& p, const Materials& materials) const {
        const Point3 q = shader.at.to_local(p);
        double slots[expr::kMaxSlots];
        for (int i = shader.first; i < shader.first + shader.count; ++i) {
            const Region& region = materials.regions[shader_regions_[i]];
            if (*Material::evaluate(region.when, q, *materials.tables, slots) != 0) return region.material;
        }
        return shader.fallback;
    }

    Vec3 face_normal(const Tri& t) const {
        return cross(positions_[t.v[1]] - positions_[t.v[0]], positions_[t.v[2]] - positions_[t.v[0]]);
    }

    // Möller–Trumbore ray/triangle intersection.
    bool intersect_triangle(const Tri& tri, const Ray& r, double t_min, double t_max, double& t,
                            double& u, double& v) const {
        const Point3& p0 = positions_[tri.v[0]];
        const Vec3 e1 = positions_[tri.v[1]] - p0;
        const Vec3 e2 = positions_[tri.v[2]] - p0;
        const Vec3 pvec = cross(r.direction, e2);
        const double det = dot(e1, pvec);
        if (std::fabs(det) < 1e-14) return false;  // ray parallel to triangle (or degenerate)
        const double inv_det = 1.0 / det;
        const Vec3 tvec = r.origin - p0;
        u = dot(tvec, pvec) * inv_det;
        if (u < 0 || u > 1) return false;
        const Vec3 qvec = cross(tvec, e1);
        v = dot(r.direction, qvec) * inv_det;
        if (v < 0 || u + v > 1) return false;
        t = dot(e2, qvec) * inv_det;
        return t > t_min && t < t_max;
    }

    // Builds the node for the triangles order_[start, end). Splits where the two halves
    // are cheapest to test (surface area heuristic), or at the median if `balanced`.
    int build(int start, int end, int depth, const std::vector<Vec3>& centroids, const std::vector<AABB>& boxes,
              bool balanced);

    std::vector<Point3> positions_;
    std::vector<Vec3> normals_;
    std::vector<Tri> tris_;
    std::vector<Shader> shaders_;
    std::vector<int> shader_regions_;
    std::vector<Node> nodes_;
    std::vector<int> order_;
    int deepest_ = 0;
};
