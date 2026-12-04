#pragma once

// Helpers that generate triangles into a Mesh: grids (parametric surfaces), boxes,
// planes, ellipsoids, tori and cylinders. Each takes the place where the object goes
// (Transform), a material and an optional shader id (see Mesh::add_shader) that can
// change the material point by point.

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

#include "geometry/mesh.h"

// Where a copy of an object goes: mirrored (z -> -z) if asked, then turned around the
// vertical axis, then moved.
struct Transform {
    Vec3 offset{0, 0, 0};
    double yaw = 0;  // radians; positive turns the front (+X) of the object towards -Z
    bool mirrored = false;
    double cos_yaw = 1, sin_yaw = 0;

    static Transform make(const Vec3& offset, double yaw, bool mirrored) {
        return {offset, yaw, mirrored, std::cos(yaw), std::sin(yaw)};
    }

    Vec3 direction_to_world(const Vec3& v) const {
        const double z = mirrored ? -v.z : v.z;
        return {cos_yaw * v.x + sin_yaw * z, v.y, -sin_yaw * v.x + cos_yaw * z};
    }
    Point3 to_world(const Point3& p) const { return offset + direction_to_world(p); }
    Point3 to_local(const Point3& p) const {
        const Vec3 d = p - offset;
        const double z = sin_yaw * d.x + cos_yaw * d.z;
        return {cos_yaw * d.x - sin_yaw * d.z, d.y, mirrored ? -z : z};
    }

    // The same placement seen in a mirror standing on the plane z = 0.
    Transform mirror_image() const { return make({offset.x, offset.y, -offset.z}, -yaw, !mirrored); }
};

using Grid = std::vector<std::vector<Point3>>;

// Connects consecutive rows of points with quads (2 triangles each).
// `wrap_rows`: the last row also connects back to the first.
// `wrap_columns`: in each row, the last point also connects back to the first.
void add_grid(Mesh& mesh, const Grid& rows, const Transform& at, bool wrap_rows, bool wrap_columns,
                     int material, bool smooth = true, int shader = -1);

void add_box(Mesh& mesh, const Point3& a, const Point3& b, const Transform& at, int material,
                    int shader = -1);

// Horizontal square at height y, centered on the origin.
void add_plane_y(Mesh& mesh, double y, double half_size, int material, int shader = -1);

// Sphere stretched by `radii` along X, Y and Z.
void add_ellipsoid(Mesh& mesh, const Point3& center, const Vec3& radii, const Transform& at, int material,
                          int shader, int segments, int stacks);

// Torus lying in the plane spanned by the unit vectors u and v.
void add_torus(Mesh& mesh, const Point3& center, const Vec3& u, const Vec3& v, double major_radius,
                      double minor_radius, const Transform& at, int material, int shader, int major_segments,
                      int minor_segments);

// Closed cylinder from point a to point b: smooth around, with two flat ends.
void add_cylinder(Mesh& mesh, const Point3& a, const Point3& b, double radius, const Transform& at,
                         int material, int shader, int segments);
