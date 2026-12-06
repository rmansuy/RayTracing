#include "gpu/tables.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>

#include "core/formula.h"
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

F3 unit(const F3& v) { return (1 / std::sqrt(dot(v, v))) * v; }

// The ray as seen by the part at rest.
void to_rest(const Part& part, const Ray& ray, F3& origin, F3& direction) {
    if (part.moving == 0) return;
    origin = origin - ray.time * F3(part.shift);
    if (part.angle != 0) {
        const F3 axis(part.axis), center(part.center);
        origin = center + turned(origin - center, axis, -part.angle * ray.time);
        direction = turned(direction, axis, -part.angle * ray.time);
    }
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

template <typename T>
std::uint32_t size_of(const std::vector<T>& table) {
    return static_cast<std::uint32_t>(table.size());
}

// Copies a formula into the tables; returns its number there.
std::uint32_t add_program(Tables& tables, const expr::Procedure& f) {
    tables.programs.push_back({size_of(tables.code), size_of(f.program.code), static_cast<std::uint32_t>(f.results),
                               static_cast<std::uint32_t>(f.program.slots)});
    for (const expr::Instr& in : f.program.code) {
        Instr flat{static_cast<std::uint32_t>(in.op), static_cast<std::uint32_t>(in.a)};
        if (in.op == expr::Op::Const) flat.arg = std::bit_cast<std::uint32_t>(static_cast<float>(in.k));
        tables.code.push_back(flat);
    }
    return size_of(tables.programs) - 1;
}

// ---- The machine of core/formula.h, in single precision ----

// The shaders name the instructions and the builtins by their numbers.
static_assert(static_cast<int>(expr::Op::Const) == 0 && static_cast<int>(expr::Op::Builtin) == 18 &&
              static_cast<int>(expr::Op::Image) == 20 && expr::kPow == 3 && expr::kClamp == 16 && expr::kFbm == 28);

std::uint32_t lattice_hash(std::int32_t x, std::int32_t y, std::int32_t z) {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 0x8da6b343u ^ static_cast<std::uint32_t>(y) * 0xd8163841u ^
                      static_cast<std::uint32_t>(z) * 0xcb1ab31fu;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return h;
}

float lattice_gradient(std::uint32_t h, float x, float y, float z) {
    h &= 15;
    const float u = h < 8 ? x : y;
    const float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

float fade(float t) { return t * t * t * (t * (t * 6 - 15) + 10); }
float lerp(float a, float b, float t) { return a + (b - a) * t; }

float noise3(float x, float y, float z) {
    if (!(std::fabs(x) < 1e9f && std::fabs(y) < 1e9f && std::fabs(z) < 1e9f)) return 0;
    const float fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
    const auto ix = static_cast<std::int32_t>(fx), iy = static_cast<std::int32_t>(fy), iz = static_cast<std::int32_t>(fz);
    x -= fx;
    y -= fy;
    z -= fz;
    auto corner = [&](int dx, int dy, int dz) {
        return lattice_gradient(lattice_hash(ix + dx, iy + dy, iz + dz), x - static_cast<float>(dx),
                                y - static_cast<float>(dy), z - static_cast<float>(dz));
    };
    const float u = fade(x), v = fade(y), w = fade(z);
    return lerp(lerp(lerp(corner(0, 0, 0), corner(1, 0, 0), u), lerp(corner(0, 1, 0), corner(1, 1, 0), u), v),
                lerp(lerp(corner(0, 0, 1), corner(1, 0, 1), u), lerp(corner(0, 1, 1), corner(1, 1, 1), u), v), w);
}

float fbm3(float x, float y, float z) {
    float sum = 0, amplitude = 0.5f;
    for (int octave = 0; octave < 5; ++octave) {
        sum += amplitude * noise3(x, y, z);
        x = x * 2 + 17.3f;
        y = y * 2 + 5.1f;
        z = z * 2 + 9.7f;
        amplitude *= 0.5f;
    }
    return sum / 0.96875f;
}

float spline(const Tables& tables, std::uint32_t curve, float x) {
    const Point2* p = tables.curve_points.data() + tables.curves[curve].first;
    const int n = static_cast<int>(tables.curves[curve].count);
    if (x <= p[0].x) return p[0].y;
    if (x >= p[n - 1].x) return p[n - 1].y;
    int i = 0;
    while (x > p[i + 1].x) ++i;
    auto slope = [&](int k) {
        const int a = std::max(k - 1, 0), b = std::min(k + 1, n - 1);
        return (p[b].y - p[a].y) / (p[b].x - p[a].x);
    };
    const float h = p[i + 1].x - p[i].x, t = (x - p[i].x) / h;
    const float t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * p[i].y + (t3 - 2 * t2 + t) * h * slope(i) + (-2 * t3 + 3 * t2) * p[i + 1].y +
           (t3 - t2) * h * slope(i + 1);
}

// Color of the endlessly repeated picture at (u, v), as Picture::at.
F3 picture_at(const Tables& tables, std::uint32_t image, float u, float v) {
    if (!(std::fabs(u) < 1e9f && std::fabs(v) < 1e9f)) return {0, 0, 0};
    const ImageRange& range = tables.images[image];
    const auto width = static_cast<int>(range.width), height = static_cast<int>(range.height);
    const float x = (u - std::floor(u)) * static_cast<float>(width) - 0.5f;
    const float y = (v - std::floor(v)) * static_cast<float>(height) - 0.5f;
    const float fx = std::floor(x), fy = std::floor(y);
    const float tx = x - fx, ty = y - fy;
    auto wrap = [](float i, int n) { return static_cast<std::uint32_t>((static_cast<int>(i) % n + n) % n); };
    const std::uint32_t x0 = wrap(fx, width), x1 = wrap(fx + 1, width), y0 = wrap(fy, height), y1 = wrap(fy + 1, height);
    auto pixel = [&](std::uint32_t px, std::uint32_t py) {
        return F3(tables.pixels.data() + range.first + (py * range.width + px) * 3);
    };
    return (1 - ty) * ((1 - tx) * pixel(x0, y0) + tx * pixel(x1, y0)) + ty * ((1 - tx) * pixel(x0, y1) + tx * pixel(x1, y1));
}

float truth(bool b) { return b ? 1.0f : 0.0f; }

float call_builtin(std::uint32_t id, const float* a) {
    switch (id) {
        case expr::kAbs: return std::fabs(a[0]);
        case expr::kSqrt: return std::sqrt(a[0]);
        case expr::kSq: return a[0] * a[0];
        case expr::kPow: return std::pow(a[0], a[1]);
        case expr::kExp: return std::exp(a[0]);
        case expr::kLog: return std::log(a[0]);
        case expr::kSin: return std::sin(a[0]);
        case expr::kCos: return std::cos(a[0]);
        case expr::kTan: return std::tan(a[0]);
        case expr::kAsin: return std::asin(a[0]);
        case expr::kAcos: return std::acos(a[0]);
        case expr::kAtan: return std::atan(a[0]);
        case expr::kAtan2: return std::atan2(a[0], a[1]);
        case expr::kHypot: return std::sqrt(a[0] * a[0] + a[1] * a[1]);
        case expr::kMin: return std::min(a[0], a[1]);
        case expr::kMax: return std::max(a[0], a[1]);
        case expr::kClamp: return std::min(std::max(a[0], a[1]), a[2]);
        case expr::kFloor: return std::floor(a[0]);
        case expr::kCeil: return std::ceil(a[0]);
        case expr::kRound: return std::round(a[0]);
        case expr::kSign: return a[0] > 0 ? 1.0f : (a[0] < 0 ? -1.0f : 0.0f);
        case expr::kSpow: {
            const float p = std::pow(std::fabs(a[0]), a[1]);
            return a[0] < 0 ? -p : p;
        }
        case expr::kSmoothstep: {
            const float t = std::min(std::max((a[2] - a[0]) / (a[1] - a[0]), 0.0f), 1.0f);
            return t * t * (3 - 2 * t);
        }
        case expr::kMix: return a[0] + (a[1] - a[0]) * a[2];
        case expr::kIf: return a[0] != 0 ? a[1] : a[2];
        case expr::kMod: return a[0] - a[1] * std::floor(a[0] / a[1]);
        case expr::kRad: return a[0] * 0.017453292519943295f;
        case expr::kNoise: return noise3(a[0], a[1], a[2]);
        case expr::kFbm: return fbm3(a[0], a[1], a[2]);
    }
    return 0;
}

}  // namespace

void run_program(const Tables& tables, std::uint32_t program, float* slots) {
    using expr::Op;
    const Program& p = tables.programs[program];
    float st[expr::kMaxStack];
    int sp = 0;
    for (std::uint32_t pc = p.first; pc < p.first + p.count; ++pc) {
        const Instr in = tables.code[pc];
        switch (static_cast<Op>(in.op)) {
            case Op::Const: st[sp++] = std::bit_cast<float>(in.arg); break;
            case Op::Load: st[sp++] = slots[in.arg]; break;
            case Op::Store: slots[in.arg] = st[--sp]; break;
            case Op::Add: --sp; st[sp - 1] += st[sp]; break;
            case Op::Sub: --sp; st[sp - 1] -= st[sp]; break;
            case Op::Mul: --sp; st[sp - 1] *= st[sp]; break;
            case Op::Div: --sp; st[sp - 1] /= st[sp]; break;
            case Op::Pow: --sp; st[sp - 1] = std::pow(st[sp - 1], st[sp]); break;
            case Op::Neg: st[sp - 1] = -st[sp - 1]; break;
            case Op::Not: st[sp - 1] = truth(st[sp - 1] == 0); break;
            case Op::Lt: --sp; st[sp - 1] = truth(st[sp - 1] < st[sp]); break;
            case Op::Gt: --sp; st[sp - 1] = truth(st[sp - 1] > st[sp]); break;
            case Op::Le: --sp; st[sp - 1] = truth(st[sp - 1] <= st[sp]); break;
            case Op::Ge: --sp; st[sp - 1] = truth(st[sp - 1] >= st[sp]); break;
            case Op::Eq: --sp; st[sp - 1] = truth(st[sp - 1] == st[sp]); break;
            case Op::Ne: --sp; st[sp - 1] = truth(st[sp - 1] != st[sp]); break;
            case Op::And: --sp; st[sp - 1] = truth(st[sp - 1] != 0 && st[sp] != 0); break;
            case Op::Or: --sp; st[sp - 1] = truth(st[sp - 1] != 0 || st[sp] != 0); break;
            case Op::Builtin: {
                sp -= expr::kBuiltins[in.arg].args;
                const float v = call_builtin(in.arg, st + sp);
                st[sp++] = v;
                break;
            }
            case Op::Curve: st[sp - 1] = spline(tables, in.arg, st[sp - 1]); break;
            case Op::Image: {
                sp -= 1;
                const F3 c = picture_at(tables, in.arg, st[sp - 1], st[sp]);
                st[sp - 1] = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;  // brightness
                break;
            }
        }
    }
}

std::uint32_t material_at(const Tables& tables, std::uint32_t surface, const float* p) {
    const Surface& s = tables.surfaces[surface];
    // The point as it was before the object was put in its place (Transform::to_local).
    const F3 d = F3(p) - F3(s.offset);
    const float z = s.sin_yaw * d.x + s.cos_yaw * d.z;
    float slots[expr::kMaxSlots];
    for (std::uint32_t k = s.first; k < s.first + s.count; ++k) {
        const Region& region = tables.regions[tables.surface_regions[k]];
        slots[0] = s.cos_yaw * d.x - s.sin_yaw * d.z;
        slots[1] = d.y;
        slots[2] = s.mirrored != 0 ? -z : z;
        run_program(tables, region.program, slots);
        if (slots[tables.programs[region.program].results] != 0) return region.material;
    }
    return s.fallback;
}

Tables flatten(const Scene& scene) {
    Tables tables;
    const expr::Tables& read = *scene.materials.tables;
    for (const expr::Curve& curve : read.curves) {
        tables.curves.push_back({size_of(tables.curve_points), size_of(curve)});
        for (const auto& [position, value] : curve)
            tables.curve_points.push_back({static_cast<float>(position), static_cast<float>(value)});
    }
    for (const Picture& picture : read.images) {
        tables.images.push_back({size_of(tables.pixels), static_cast<std::uint32_t>(picture.width),
                                 static_cast<std::uint32_t>(picture.height)});
        tables.pixels.insert(tables.pixels.end(), picture.rgb.begin(), picture.rgb.end());
    }
    for (const ::Material& m : scene.materials.list) {
        Material flat{};
        store(flat.albedo, m.albedo);
        flat.type = static_cast<std::uint32_t>(m.type);
        flat.bump = m.bump ? add_program(tables, m.bump) : kNothing;
        flat.bump_step = static_cast<float>(m.bump_step);
        tables.materials.push_back(flat);
    }
    for (const ::Region& region : scene.materials.regions)
        tables.regions.push_back({add_program(tables, region.when), static_cast<std::uint32_t>(region.material)});

    std::uint32_t id_base = 0;
    for (const ::Part& part : scene.parts) {
        const Mesh& mesh = part.mesh;
        const auto node_base = static_cast<std::uint32_t>(tables.nodes.size());
        const auto triangle_base = static_cast<std::uint32_t>(tables.triangles.size());
        const std::uint32_t surface_base = size_of(tables.surfaces);
        for (const Mesh::Shader& shader : mesh.shaders()) {
            Surface surface{};
            store(surface.offset, shader.at.offset);
            surface.cos_yaw = static_cast<float>(shader.at.cos_yaw);
            surface.sin_yaw = static_cast<float>(shader.at.sin_yaw);
            surface.mirrored = shader.at.mirrored ? 1 : 0;
            surface.first = size_of(tables.surface_regions);
            surface.count = static_cast<std::uint32_t>(shader.count);
            surface.fallback = static_cast<std::uint32_t>(shader.fallback);
            for (int k = shader.first; k < shader.first + shader.count; ++k)
                tables.surface_regions.push_back(static_cast<std::uint32_t>(mesh.shader_regions()[static_cast<std::size_t>(k)]));
            tables.surfaces.push_back(surface);
        }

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
            t.surface = tri.shader < 0 ? kNothing : surface_base + static_cast<std::uint32_t>(tri.shader);
            tables.triangles.push_back(t);
            Corners c{};
            c.smooth = tri.smooth ? 1 : 0;
            if (tri.smooth) {
                store(c.n0, mesh.normals()[static_cast<std::size_t>(tri.v[0])]);
                store(c.n1, mesh.normals()[static_cast<std::size_t>(tri.v[1])]);
                store(c.n2, mesh.normals()[static_cast<std::size_t>(tri.v[2])]);
            }
            tables.corners.push_back(c);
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
    FirstHit best{kFar, kNothing, 0, 0, kNothing, 0};
    for (std::uint32_t part_index = 0; part_index < size_of(tables.parts); ++part_index) {
        const Part& part = tables.parts[part_index];
        if (part.root == kNothing) continue;
        F3 origin(ray.origin), direction(ray.direction);
        to_rest(part, ray, origin, direction);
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
                    if (!(t > t_min && t < best.t)) continue;
                    std::uint32_t material = tri.material;
                    if (tri.surface != kNothing) {
                        float at[3];
                        store(at, origin + t * direction);
                        material = material_at(tables, tri.surface, at);
                        if (material == kNothing) continue;  // hole: the ray goes through
                    }
                    best = {t, k, u, v, material, part_index};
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

namespace {

// Height of the relief of a material at the point p.
float relief(const Tables& tables, std::uint32_t program, const F3& p, float* slots) {
    slots[0] = p.x;
    slots[1] = p.y;
    slots[2] = p.z;
    run_program(tables, program, slots);
    return slots[tables.programs[program].results];
}

// Normal n tilted by the relief around the point p, for a ray arriving along `dir`
// (as Material::bumped_normal).
F3 bumped_normal(const Tables& tables, const Material& m, const F3& p, const F3& n, const F3& dir) {
    float slots[expr::kMaxSlots];
    const float e = m.bump_step, h = relief(tables, m.bump, p, slots);
    F3 slope{(relief(tables, m.bump, p + F3{e, 0, 0}, slots) - h) / e,
             (relief(tables, m.bump, p + F3{0, e, 0}, slots) - h) / e,
             (relief(tables, m.bump, p + F3{0, 0, e}, slots) - h) / e};
    slope = slope - dot(slope, n) * n;  // keep only the slope along the surface
    const F3 tilted = n - slope;
    if (!(dot(tilted, tilted) > 1e-12f)) return n;
    const F3 b = unit(tilted);
    return dot(b, dir) < 0 ? b : n;  // never tilted away from the viewer
}

}  // namespace

SurfaceHit surface_hit(const Tables& tables, const Ray& ray, float t_min) {
    const FirstHit first = first_hit(tables, ray, t_min);
    SurfaceHit hit{};
    hit.t = first.t;
    hit.triangle = first.triangle;
    hit.material = first.material;
    if (first.triangle == kNothing) return hit;

    const Part& part = tables.parts[first.part];
    F3 origin(ray.origin), direction(ray.direction);
    to_rest(part, ray, origin, direction);

    // As the end of Mesh::intersect.
    const Triangle& tri = tables.triangles[first.triangle];
    const Corners& corners = tables.corners[first.triangle];
    const F3 p0(tri.p0);
    const F3 geometric = unit(cross(F3(tri.p1) - p0, F3(tri.p2) - p0));
    F3 n = geometric;
    if (corners.smooth != 0) {
        const F3 interp = (1 - first.u - first.v) * F3(corners.n0) + first.u * F3(corners.n1) + first.v * F3(corners.n2);
        if (dot(interp, interp) > 1e-12f) n = unit(interp);
    }
    const bool front = dot(direction, geometric) < 0;
    // The smoothed normal is put on the side the ray comes from; where it still looks
    // away from the ray (grazing hits), the true normal of the triangle is used.
    const F3 facing = front ? geometric : -1.0f * geometric;
    if (dot(n, facing) < 0) n = -1.0f * n;
    if (dot(direction, n) >= 0) n = facing;
    const Material& m = tables.materials[first.material];
    if (m.bump != kNothing) n = bumped_normal(tables, m, origin + first.t * direction, n, unit(direction));

    // Back to the world, for a part that moves.
    if (part.moving != 0 && part.angle != 0) n = turned(n, F3(part.axis), part.angle * ray.time);
    hit.front = front ? 1 : 0;
    store(hit.point, F3(ray.origin) + first.t * F3(ray.direction));
    store(hit.normal, n);
    return hit;
}

}  // namespace gpu
