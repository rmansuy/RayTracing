#include "geometry/mesh_builders.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

void add_grid(Mesh& mesh, const Grid& rows, const Transform& at, bool wrap_rows, bool wrap_columns,
                     int material, bool smooth, int shader) {
    const int n_rows = static_cast<int>(rows.size());
    const int n_cols = static_cast<int>(rows[0].size());
    auto same = [](const Point3& a, const Point3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; };

    std::vector<std::vector<int>> ids(n_rows, std::vector<int>(n_cols));
    for (int i = 0; i < n_rows; ++i) {
        // A row squeezed into one point (pole of a sphere, center of a disc) is one vertex.
        const bool single = std::all_of(rows[i].begin(), rows[i].end(),
                                        [&](const Point3& p) { return same(p, rows[i][0]); });
        for (int j = 0; j < n_cols; ++j)
            ids[i][j] = (single && j > 0) ? ids[i][0] : mesh.add_vertex(at.to_world(rows[i][j]));
    }

    // A mirrored copy lists its corners the other way round, so that "outside" stays outside.
    auto triangle = [&](int a, int b, int c) {
        if (a == b || b == c || a == c) return;
        if (at.mirrored) std::swap(b, c);
        mesh.add_triangle(a, b, c, material, smooth, shader);
    };
    const int strips = wrap_rows ? n_rows : n_rows - 1;
    const int columns = wrap_columns ? n_cols : n_cols - 1;
    for (int i = 0; i < strips; ++i) {
        const int i2 = (i + 1) % n_rows;
        for (int j = 0; j < columns; ++j) {
            const int j2 = (j + 1) % n_cols;
            triangle(ids[i][j], ids[i2][j], ids[i2][j2]);
            triangle(ids[i][j], ids[i2][j2], ids[i][j2]);
        }
    }
}

void add_box(Mesh& mesh, const Point3& a, const Point3& b, const Transform& at, int material,
                    int shader) {
    const Point3 lo{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
    const Point3 hi{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
    int v[8];
    for (int i = 0; i < 8; ++i) {
        v[i] = mesh.add_vertex(at.to_world({(i & 1) ? hi.x : lo.x, (i & 2) ? hi.y : lo.y, (i & 4) ? hi.z : lo.z}));
    }
    const int faces[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4},
                             {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    for (const auto& f : faces) {
        const int p = at.mirrored ? 3 : 1, q = at.mirrored ? 1 : 3;
        mesh.add_triangle(v[f[0]], v[f[p]], v[f[2]], material, false, shader);
        mesh.add_triangle(v[f[0]], v[f[2]], v[f[q]], material, false, shader);
    }
}

void add_plane_y(Mesh& mesh, double y, double half_size, int material, int shader) {
    const int a = mesh.add_vertex({-half_size, y, -half_size});
    const int b = mesh.add_vertex({half_size, y, -half_size});
    const int c = mesh.add_vertex({half_size, y, half_size});
    const int d = mesh.add_vertex({-half_size, y, half_size});
    mesh.add_triangle(a, c, b, material, false, shader);
    mesh.add_triangle(a, d, c, material, false, shader);
}

void add_ellipsoid(Mesh& mesh, const Point3& center, const Vec3& radii, const Transform& at, int material,
                          int shader, int segments, int stacks) {
    Grid rows;
    for (int i = 0; i <= stacks; ++i) {
        // The poles are exact, so that each one is a single point.
        const double lat = -std::numbers::pi / 2 + std::numbers::pi * i / stacks;
        const double ring = (i == 0 || i == stacks) ? 0.0 : std::cos(lat);
        const double height = i == 0 ? -1.0 : (i == stacks ? 1.0 : std::sin(lat));
        std::vector<Point3> row;
        for (int j = 0; j < segments; ++j) {
            const double lon = 2 * std::numbers::pi * j / segments;
            row.push_back(center + radii * Vec3{ring * std::cos(lon), height, ring * std::sin(lon)});
        }
        rows.push_back(row);
    }
    add_grid(mesh, rows, at, false, true, material, true, shader);
}

void add_torus(Mesh& mesh, const Point3& center, const Vec3& u, const Vec3& v, double major_radius,
                      double minor_radius, const Transform& at, int material, int shader, int major_segments,
                      int minor_segments) {
    const Vec3 w = cross(u, v);
    Grid rows;
    for (int i = 0; i < major_segments; ++i) {
        const double theta = 2 * std::numbers::pi * i / major_segments;
        const Vec3 radial = std::cos(theta) * u + std::sin(theta) * v;
        std::vector<Point3> row;
        for (int j = 0; j < minor_segments; ++j) {
            const double phi = 2 * std::numbers::pi * j / minor_segments;
            row.push_back(center + (major_radius + minor_radius * std::cos(phi)) * radial +
                          minor_radius * std::sin(phi) * w);
        }
        rows.push_back(row);
    }
    add_grid(mesh, rows, at, true, true, material, true, shader);
}

void add_cylinder(Mesh& mesh, const Point3& a, const Point3& b, double radius, const Transform& at,
                         int material, int shader, int segments) {
    const Vec3 axis = unit_vector(b - a);
    // Cross-section axes; along Z they are simply X and Y.
    Vec3 e1{1, 0, 0}, e2{0, 1, 0};
    if (std::fabs(axis.z) < 0.999) {
        e1 = unit_vector(cross(axis, std::fabs(axis.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0}));
        e2 = cross(axis, e1);
    }
    auto ring = [&](const Point3& c, double r) {
        std::vector<Point3> pts;
        for (int j = 0; j < segments; ++j) {
            const double t = 2 * std::numbers::pi * j / segments;
            pts.push_back(c + r * std::cos(t) * e1 + r * std::sin(t) * e2);
        }
        return pts;
    };
    add_grid(mesh, {ring(a, 0), ring(a, radius)}, at, false, true, material, false, shader);
    add_grid(mesh, {ring(a, radius), ring(b, radius)}, at, false, true, material, true, shader);
    add_grid(mesh, {ring(b, radius), ring(b, 0)}, at, false, true, material, false, shader);
}
