#include "gpu/tables.h"

#include <cmath>
#include <cstddef>

#include "core/sampling.h"

namespace gpu {

namespace {

// Three numbers in single precision, with just the operations the walk needs.
struct F3 {
    float x, y, z;
    F3(float x, float y, float z) : x(x), y(y), z(z) {}
    explicit F3(const float* p) : x(p[0]), y(p[1]), z(p[2]) {}
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
F3 operator+(const F3& a, const F3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
F3 operator-(const F3& a, const F3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
F3 operator*(float k, const F3& a) { return {k * a.x, k * a.y, k * a.z}; }
float dot(const F3& a, const F3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
F3 cross(const F3& a, const F3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

void store(float* to, const Vec3& v) {
    to[0] = static_cast<float>(v.x);
    to[1] = static_cast<float>(v.y);
    to[2] = static_cast<float>(v.z);
}
void store(float* to, const F3& v) {
    to[0] = v.x;
    to[1] = v.y;
    to[2] = v.z;
}

// A random number in [0, 1) that single precision holds exactly.
float random_float(Rng& rng) { return static_cast<float>(rng() >> 8) * (1.0f / 16777216.0f); }

F3 turned(const F3& v, const F3& axis, float angle) {
    const float c = std::cos(angle), s = std::sin(angle);
    return c * v + s * cross(axis, v) + ((1 - c) * dot(axis, v)) * axis;
}

// Distance at which the ray enters the box, or -1 if it misses it between t_min and t_max.
float enters(const Node& node, const F3& origin, const F3& inv_dir, float t_min, float t_max) {
    for (int i = 0; i < 3; ++i) {
        float t0 = (node.lo[i] - origin[i]) * inv_dir[i];
        float t1 = (node.hi[i] - origin[i]) * inv_dir[i];
        if (inv_dir[i] < 0) {
            const float swapped = t0;
            t0 = t1;
            t1 = swapped;
        }
        t_min = t0 > t_min ? t0 : t_min;
        t_max = t1 < t_max ? t1 : t_max;
        if (t_max < t_min) return -1;
    }
    return t_min;
}

}  // namespace

Tables flatten(const Scene& scene) {
    Tables tables;
    std::uint32_t id_base = 0;
    for (const ::Part& part : scene.parts) {
        const Mesh& mesh = part.mesh;
        const auto node_base = static_cast<std::uint32_t>(tables.nodes.size());
        const auto triangle_base = static_cast<std::uint32_t>(tables.triangles.size());

        Part flat{};
        flat.root = mesh.nodes().empty() ? kNothing : node_base;
        flat.moving = part.moving ? 1 : 0;
        flat.shadow = part.shadow ? 1 : 0;
        store(flat.shift, part.motion.shift);
        flat.angle = static_cast<float>(part.motion.angle);
        store(flat.axis, part.motion.axis);
        store(flat.center, part.motion.center);
        tables.parts.push_back(flat);

        for (const Mesh::Node& node : mesh.nodes()) {
            Node n{};
            store(n.lo, node.box.lo);
            store(n.hi, node.box.hi);
            if (node.count > 0) {
                n.a = triangle_base + static_cast<std::uint32_t>(node.start);
                n.b = static_cast<std::uint32_t>(node.count) | kLeaf;
            } else {
                n.a = node_base + static_cast<std::uint32_t>(node.left);
                n.b = node_base + static_cast<std::uint32_t>(node.right);
            }
            tables.nodes.push_back(n);
        }
        for (const int index : mesh.order()) {
            const Mesh::Tri& tri = mesh.triangles()[static_cast<std::size_t>(index)];
            Triangle t{};
            store(t.p0, mesh.vertex(tri.v[0]));
            store(t.p1, mesh.vertex(tri.v[1]));
            store(t.p2, mesh.vertex(tri.v[2]));
            t.id = id_base + static_cast<std::uint32_t>(index);
            t.material = static_cast<std::uint32_t>(tri.material);
            t.regions = tri.shader < 0 ? kNothing : static_cast<std::uint32_t>(tri.shader);
            tables.triangles.push_back(t);
        }
        id_base += static_cast<std::uint32_t>(mesh.triangle_count());
    }
    return tables;
}

View make_view(const Camera& camera, int width, int height, int samples, double t_min) {
    View view{};
    store(view.look_from, camera.look_from());
    view.lens_radius = static_cast<float>(camera.lens_radius());
    store(view.pixel00, camera.pixel00());
    store(view.pixel_du, camera.pixel_du());
    store(view.pixel_dv, camera.pixel_dv());
    store(view.lens_u, camera.lens_u());
    store(view.lens_v, camera.lens_v());
    view.width = static_cast<std::uint32_t>(width);
    view.height = static_cast<std::uint32_t>(height);
    view.samples = static_cast<std::uint32_t>(samples);
    view.grid = static_cast<std::uint32_t>(std::sqrt(static_cast<double>(samples)));
    view.sample = 0;
    view.t_min = static_cast<float>(t_min);
    return view;
}

Ray camera_ray(const View& view, std::uint32_t i, std::uint32_t j) {
    Rng rng{view.sample, std::uint64_t{j} * view.width + i};
    float du = random_float(rng), dv = random_float(rng);
    if (view.sample < view.grid * view.grid) {
        du = (static_cast<float>(view.sample % view.grid) + du) / static_cast<float>(view.grid);
        dv = (static_cast<float>(view.sample / view.grid) + dv) / static_cast<float>(view.grid);
    }
    const F3 target = F3(view.pixel00) + (static_cast<float>(i) + du) * F3(view.pixel_du) +
                      (static_cast<float>(j) + dv) * F3(view.pixel_dv);
    F3 origin(view.look_from);
    if (view.lens_radius > 0) {
        float x, y;
        do {
            x = 2 * random_float(rng) - 1;
            y = 2 * random_float(rng) - 1;
        } while (x * x + y * y >= 1);
        origin = origin + view.lens_radius * (x * F3(view.lens_u) + y * F3(view.lens_v));
    }
    Ray ray{};
    store(ray.origin, origin);
    store(ray.direction, target - origin);
    // Each sample is taken at its own moment of the exposure, spread evenly.
    ray.time = (static_cast<float>(view.sample * 7919u % view.samples) + random_float(rng)) /
                   static_cast<float>(view.samples) - 0.5f;
    return ray;
}

FirstHit first_hit(const Tables& tables, const Ray& ray, float t_min) {
    FirstHit best{kFar, kNothing, 0, 0};
    for (const Part& part : tables.parts) {
        if (part.root == kNothing) continue;
        // The ray as seen by the part at rest.
        F3 origin(ray.origin), direction(ray.direction);
        if (part.moving != 0) {
            origin = origin - ray.time * F3(part.shift);
            if (part.angle != 0) {
                const F3 axis(part.axis), center(part.center);
                origin = center + turned(origin - center, axis, -part.angle * ray.time);
                direction = turned(direction, axis, -part.angle * ray.time);
            }
        }
        const F3 inv_dir{1 / direction.x, 1 / direction.y, 1 / direction.z};

        std::uint32_t stack_node[kStackSize];
        float stack_t[kStackSize];
        int top = 0;
        const float t_root = enters(tables.nodes[part.root], origin, inv_dir, t_min, best.t);
        if (t_root < 0) continue;
        stack_node[0] = part.root;
        stack_t[0] = t_root;
        top = 1;
        while (top > 0) {
            --top;
            if (stack_t[top] > best.t) continue;  // a closer hit was found in the meantime
            const Node& node = tables.nodes[stack_node[top]];
            if ((node.b & kLeaf) != 0) {
                const std::uint32_t end = node.a + (node.b & ~kLeaf);
                for (std::uint32_t k = node.a; k < end; ++k) {
                    // Möller–Trumbore, as Mesh::intersect_triangle.
                    const Triangle& tri = tables.triangles[k];
                    const F3 p0(tri.p0);
                    const F3 e1 = F3(tri.p1) - p0, e2 = F3(tri.p2) - p0;
                    const F3 pvec = cross(direction, e2);
                    const float det = dot(e1, pvec);
                    if (std::fabs(det) < 1e-14f) continue;
                    const float inv_det = 1 / det;
                    const F3 tvec = origin - p0;
                    const float u = dot(tvec, pvec) * inv_det;
                    if (u < 0 || u > 1) continue;
                    const F3 qvec = cross(tvec, e1);
                    const float v = dot(direction, qvec) * inv_det;
                    if (v < 0 || u + v > 1) continue;
                    const float t = dot(e2, qvec) * inv_det;
                    if (t > t_min && t < best.t) best = {t, k, u, v};
                }
                continue;
            }
            // The nearer child is visited first: its hits often let the other one be skipped.
            const float t_a = enters(tables.nodes[node.a], origin, inv_dir, t_min, best.t);
            const float t_b = enters(tables.nodes[node.b], origin, inv_dir, t_min, best.t);
            if (t_a >= 0 && t_b >= 0) {
                const bool a_first = t_a <= t_b;
                stack_node[top] = a_first ? node.b : node.a;
                stack_t[top++] = a_first ? t_b : t_a;
                stack_node[top] = a_first ? node.a : node.b;
                stack_t[top++] = a_first ? t_a : t_b;
            } else if (t_a >= 0) {
                stack_node[top] = node.a;
                stack_t[top++] = t_a;
            } else if (t_b >= 0) {
                stack_node[top] = node.b;
                stack_t[top++] = t_b;
            }
        }
    }
    return best;
}

}  // namespace gpu
