#include "geometry/mesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "core/ray.h"
#include "geometry/material.h"

void Mesh::finalize() {
    normals_.assign(positions_.size(), Vec3{0, 0, 0});
    for (const Tri& t : tris_) {
        if (!t.smooth) continue;
        const Vec3 n = face_normal(t);  // area-weighted
        for (int v : t.v) normals_[v] += n;
    }
    for (Vec3& n : normals_) {
        if (n.length_squared() > 0) n = unit_vector(n);
    }

    order_.resize(tris_.size());
    std::vector<Vec3> centroids(tris_.size());
    std::vector<AABB> boxes(tris_.size());
    for (std::size_t i = 0; i < tris_.size(); ++i) {
        order_[i] = static_cast<int>(i);
        for (int v : tris_[i].v) boxes[i].grow(positions_[v]);
        centroids[i] = 0.5 * (boxes[i].lo + boxes[i].hi);
    }
    for (bool balanced : {false, true}) {
        nodes_.clear();
        deepest_ = 0;
        if (!tris_.empty()) build(0, static_cast<int>(tris_.size()), 1, centroids, boxes, balanced);
        if (deepest_ < kStackSize - 2) break;  // otherwise rebuild as a balanced (shallow) tree
    }
}

std::optional<Hit> Mesh::intersect(const Ray& r, double t_min, double t_max, const Materials& materials) const {
    if (nodes_.empty()) return std::nullopt;

    const Vec3 inv_dir{1.0 / r.direction.x, 1.0 / r.direction.y, 1.0 / r.direction.z};
    int best = -1, best_material = 0;
    double best_u = 0, best_v = 0;

    struct Entry {
        int node;
        double t;  // distance at which the ray enters the node
    };
    Entry stack[kStackSize];
    int top = 0;
    double t_root;
    if (!nodes_[0].box.hit(r, inv_dir, t_min, t_max, t_root)) return std::nullopt;
    stack[top++] = {0, t_root};

    while (top > 0) {
        const Entry entry = stack[--top];
        if (entry.t > t_max) continue;  // a closer hit was found in the meantime
        const Node& node = nodes_[entry.node];
        if (node.count > 0) {
            for (int i = node.start; i < node.start + node.count; ++i) {
                const Tri& tri = tris_[order_[i]];
                double t, u, v;
                if (!intersect_triangle(tri, r, t_min, t_max, t, u, v)) continue;
                int material = tri.material;
                if (tri.shader >= 0) {
                    material = material_at(shaders_[tri.shader], r.at(t), materials);
                    if (material < 0) continue;  // hole: the ray goes through
                }
                t_max = t;  // keep only closer hits from now on
                best = order_[i];
                best_u = u;
                best_v = v;
                best_material = material;
            }
            continue;
        }
        // Visit the nearer child first: its hits often let us skip the other one.
        double t_left, t_right;
        const bool hit_left = nodes_[node.left].box.hit(r, inv_dir, t_min, t_max, t_left);
        const bool hit_right = nodes_[node.right].box.hit(r, inv_dir, t_min, t_max, t_right);
        if (hit_left && hit_right) {
            if (t_left <= t_right) {
                stack[top++] = {node.right, t_right};
                stack[top++] = {node.left, t_left};
            } else {
                stack[top++] = {node.left, t_left};
                stack[top++] = {node.right, t_right};
            }
        } else if (hit_left) {
            stack[top++] = {node.left, t_left};
        } else if (hit_right) {
            stack[top++] = {node.right, t_right};
        }
    }
    if (best < 0) return std::nullopt;

    const Tri& tri = tris_[best];
    const Vec3 geometric = unit_vector(face_normal(tri));
    Vec3 n = geometric;
    if (tri.smooth) {
        const Vec3 interp = (1 - best_u - best_v) * normals_[tri.v[0]] +
                            best_u * normals_[tri.v[1]] + best_v * normals_[tri.v[2]];
        if (interp.length_squared() > 1e-12) n = unit_vector(interp);
    }
    const bool front = dot(r.direction, geometric) < 0;
    // The smoothed normal is put on the side of the surface the ray comes from. On a hit
    // that grazes the surface it can still look away from the ray: the true normal of the
    // triangle is used then (turned towards the ray, the smoothed one would point into the
    // object and the next rays would be trapped inside it).
    const Vec3 facing = front ? geometric : -geometric;
    if (dot(n, facing) < 0) n = -n;
    if (dot(r.direction, n) >= 0) n = facing;
    const Material& m = materials[best_material];
    const Point3 p = r.at(t_max);
    if (m.bump) n = m.bumped_normal(p, n, unit_vector(r.direction), *materials.tables);
    return Hit{t_max, p, n, front, best_material, p};
}

Color Mesh::transmittance(const Ray& r, double t_min, double t_max, const Materials& materials) const {
    Color through{1, 1, 1};
    if (nodes_.empty()) return through;

    const Vec3 inv_dir{1.0 / r.direction.x, 1.0 / r.direction.y, 1.0 / r.direction.z};
    int stack[kStackSize];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const Node& node = nodes_[stack[--top]];
        double t_enter;
        if (!node.box.hit(r, inv_dir, t_min, t_max, t_enter)) continue;
        if (node.count == 0) {
            stack[top++] = node.left;
            stack[top++] = node.right;
            continue;
        }
        for (int i = node.start; i < node.start + node.count; ++i) {
            const Tri& tri = tris_[order_[i]];
            double t, u, v;
            if (!intersect_triangle(tri, r, t_min, t_max, t, u, v)) continue;
            int material = tri.material;
            if (tri.shader >= 0) {
                material = material_at(shaders_[tri.shader], r.at(t), materials);
                if (material < 0) continue;
            }
            const Material& m = materials[material];
            if (!m.lets_light_through()) return {0, 0, 0};
            if (m.type != Material::Type::Light) through = through * m.albedo;
        }
    }
    return through;
}

int Mesh::build(int start, int end, int depth, const std::vector<Vec3>& centroids, const std::vector<AABB>& boxes, bool balanced) {
    const int index = static_cast<int>(nodes_.size());
    nodes_.push_back({});
    deepest_ = std::max(deepest_, depth);

    AABB box, centroid_box;
    for (int i = start; i < end; ++i) {
        box.grow(boxes[order_[i]]);
        centroid_box.grow(centroids[order_[i]]);
    }
    nodes_[index].box = box;

    const int count = end - start;
    if (count <= 4) {
        nodes_[index].start = start;
        nodes_[index].count = count;
        return index;
    }

    const int axis = centroid_box.longest_axis();
    const double lo = centroid_box.lo[axis], extent = centroid_box.hi[axis] - lo;
    int mid = -1;

    if (!balanced && extent > 1e-12) {
        constexpr int kBins = 16;
        AABB bin_box[kBins];
        int bin_count[kBins] = {};
        auto bin_of = [&](int tri) {
            return std::min(kBins - 1, static_cast<int>((centroids[tri][axis] - lo) / extent * kBins));
        };
        for (int i = start; i < end; ++i) {
            const int b = bin_of(order_[i]);
            ++bin_count[b];
            bin_box[b].grow(boxes[order_[i]]);
        }
        double left_cost[kBins - 1], right_cost[kBins - 1];
        AABB acc;
        int n = 0;
        for (int b = 0; b < kBins - 1; ++b) {
            acc.grow(bin_box[b]);
            n += bin_count[b];
            left_cost[b] = n > 0 ? n * acc.area() : -1;
        }
        acc = AABB{};
        n = 0;
        for (int b = kBins - 1; b > 0; --b) {
            acc.grow(bin_box[b]);
            n += bin_count[b];
            right_cost[b - 1] = n > 0 ? n * acc.area() : -1;
        }
        int best_bin = -1;
        double best_cost = std::numeric_limits<double>::infinity();
        for (int b = 0; b < kBins - 1; ++b) {
            if (left_cost[b] < 0 || right_cost[b] < 0) continue;  // one side would be empty
            if (left_cost[b] + right_cost[b] < best_cost) {
                best_cost = left_cost[b] + right_cost[b];
                best_bin = b;
            }
        }
        if (best_bin >= 0) {
            const auto first_right = std::partition(order_.begin() + start, order_.begin() + end,
                                                    [&](int tri) { return bin_of(tri) <= best_bin; });
            mid = static_cast<int>(first_right - order_.begin());
        }
    }
    if (mid <= start || mid >= end) {  // fallback: median along the longest axis
        mid = start + count / 2;
        std::nth_element(order_.begin() + start, order_.begin() + mid, order_.begin() + end,
                         [&](int a, int b) { return centroids[a][axis] < centroids[b][axis]; });
    }

    const int left = build(start, mid, depth + 1, centroids, boxes, balanced);
    const int right = build(mid, end, depth + 1, centroids, boxes, balanced);
    nodes_[index].left = left;
    nodes_[index].right = right;
    return index;
}
