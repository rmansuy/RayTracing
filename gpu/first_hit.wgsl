// For one sample of every pixel: the ray of the camera, and the first triangle it meets.
// Follows gpu::camera_ray and gpu::first_hit (src/gpu/tables.cpp) step by step; the
// tables are the ones of src/gpu/tables.h. Needs rng.wgsl and formula.wgsl before it.

const LEAF = 0x80000000u;
const NOTHING = 0xffffffffu;
const FAR = 3.0e38;
const STACK_SIZE = 96;

struct View {
    look_from: vec3f, lens_radius: f32,
    pixel00: vec3f, width: u32,
    pixel_du: vec3f, height: u32,
    pixel_dv: vec3f, samples: u32,
    lens_u: vec3f, grid: u32,
    lens_v: vec3f, sample: u32,
    t_min: f32,
}

struct Node { lo: vec3f, a: u32, hi: vec3f, b: u32 }
struct Triangle { p0: vec3f, id: u32, p1: vec3f, material: u32, p2: vec3f, surface: u32 }
struct Part {
    root: u32, moving: u32, shadow: u32, unused: u32,
    shift: vec3f, angle: f32,
    axis: vec3f, unused2: f32,
    center: vec3f, unused3: f32,
}
struct Ray { origin: vec3f, direction: vec3f, time: f32 }
struct FirstHit { t: f32, triangle: u32, u: f32, v: f32, material: u32 }

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(3) var<storage, read> parts: array<Part>;
@group(0) @binding(4) var<storage, read_write> hits: array<FirstHit>;
@group(0) @binding(5) var<storage, read> code: array<Instr>;
@group(0) @binding(6) var<storage, read> programs: array<Program>;
@group(0) @binding(7) var<storage, read> regions: array<Region>;
@group(0) @binding(8) var<storage, read> surfaces: array<Surface>;
@group(0) @binding(9) var<storage, read> surface_regions: array<u32>;
@group(0) @binding(10) var<storage, read> curves: array<CurveRange>;
@group(0) @binding(11) var<storage, read> curve_points: array<vec2f>;
@group(0) @binding(12) var<storage, read> images: array<ImageRange>;
@group(0) @binding(13) var<storage, read> pixels: array<f32>;

fn camera_ray(i: u32, j: u32) -> Ray {
    var rng = rng_start(view.sample, j * view.width + i);
    var du = random_float(&rng);
    var dv = random_float(&rng);
    if (view.sample < view.grid * view.grid) {
        du = (f32(view.sample % view.grid) + du) / f32(view.grid);
        dv = (f32(view.sample / view.grid) + dv) / f32(view.grid);
    }
    let target_point = view.pixel00 + (f32(i) + du) * view.pixel_du + (f32(j) + dv) * view.pixel_dv;
    var origin = view.look_from;
    if (view.lens_radius > 0.0) {
        var x: f32;
        var y: f32;
        loop {
            x = 2.0 * random_float(&rng) - 1.0;
            y = 2.0 * random_float(&rng) - 1.0;
            if (x * x + y * y < 1.0) { break; }
        }
        origin = origin + view.lens_radius * (x * view.lens_u + y * view.lens_v);
    }
    // Each sample is taken at its own moment of the exposure, spread evenly.
    let time = (f32(view.sample * 7919u % view.samples) + random_float(&rng)) / f32(view.samples) - 0.5;
    return Ray(origin, target_point - origin, time);
}

fn turned(v: vec3f, axis: vec3f, angle: f32) -> vec3f {
    let c = cos(angle);
    let s = sin(angle);
    return c * v + s * cross(axis, v) + ((1.0 - c) * dot(axis, v)) * axis;
}

// Distance at which the ray enters the box, or -1 if it misses it between t_min and t_max.
fn enters(index: u32, origin: vec3f, inv_dir: vec3f, t_min_in: f32, t_max_in: f32) -> f32 {
    let lo = nodes[index].lo;
    let hi = nodes[index].hi;
    var t_min = t_min_in;
    var t_max = t_max_in;
    for (var i = 0; i < 3; i++) {
        var t0 = (lo[i] - origin[i]) * inv_dir[i];
        var t1 = (hi[i] - origin[i]) * inv_dir[i];
        if (inv_dir[i] < 0.0) {
            let swapped = t0;
            t0 = t1;
            t1 = swapped;
        }
        if (t0 > t_min) { t_min = t0; }
        if (t1 < t_max) { t_max = t1; }
        if (t_max < t_min) { return -1.0; }
    }
    return t_min;
}

fn first_hit(ray: Ray, t_min: f32) -> FirstHit {
    var best = FirstHit(FAR, NOTHING, 0.0, 0.0, NOTHING);
    var stack_node: array<u32, STACK_SIZE>;
    var stack_t: array<f32, STACK_SIZE>;
    var scratch: Scratch;
    let part_count = arrayLength(&parts);
    for (var p = 0u; p < part_count; p++) {
        let part = parts[p];
        if (part.root == NOTHING) { continue; }
        // The ray as seen by the part at rest.
        var origin = ray.origin;
        var direction = ray.direction;
        if (part.moving != 0u) {
            origin = origin - ray.time * part.shift;
            if (part.angle != 0.0) {
                origin = part.center + turned(origin - part.center, part.axis, -part.angle * ray.time);
                direction = turned(direction, part.axis, -part.angle * ray.time);
            }
        }
        let inv_dir = vec3f(1.0) / direction;

        let t_root = enters(part.root, origin, inv_dir, t_min, best.t);
        if (t_root < 0.0) { continue; }
        stack_node[0] = part.root;
        stack_t[0] = t_root;
        var top = 1;
        while (top > 0) {
            top--;
            if (stack_t[top] > best.t) { continue; }  // a closer hit was found in the meantime
            let node = nodes[stack_node[top]];
            if ((node.b & LEAF) != 0u) {
                let end = node.a + (node.b & ~LEAF);
                for (var k = node.a; k < end; k++) {
                    // Möller–Trumbore.
                    let p0 = triangles[k].p0;
                    let e1 = triangles[k].p1 - p0;
                    let e2 = triangles[k].p2 - p0;
                    let pvec = cross(direction, e2);
                    let det = dot(e1, pvec);
                    if (abs(det) < 1e-14) { continue; }
                    let inv_det = 1.0 / det;
                    let tvec = origin - p0;
                    let u = dot(tvec, pvec) * inv_det;
                    if (u < 0.0 || u > 1.0) { continue; }
                    let qvec = cross(tvec, e1);
                    let v = dot(direction, qvec) * inv_det;
                    if (v < 0.0 || u + v > 1.0) { continue; }
                    let t = dot(e2, qvec) * inv_det;
                    if (!(t > t_min && t < best.t)) { continue; }
                    var material = triangles[k].material;
                    let surface = triangles[k].surface;
                    if (surface != NOTHING) {
                        material = material_at(surface, origin + t * direction, &scratch);
                        if (material == NOTHING) { continue; }  // hole: the ray goes through
                    }
                    best = FirstHit(t, k, u, v, material);
                }
                continue;
            }
            // The nearer child is visited first: its hits often let the other one be skipped.
            let t_a = enters(node.a, origin, inv_dir, t_min, best.t);
            let t_b = enters(node.b, origin, inv_dir, t_min, best.t);
            if (t_a >= 0.0 && t_b >= 0.0) {
                let a_first = t_a <= t_b;
                stack_node[top] = select(node.a, node.b, a_first);
                stack_t[top] = select(t_a, t_b, a_first);
                top++;
                stack_node[top] = select(node.b, node.a, a_first);
                stack_t[top] = select(t_b, t_a, a_first);
                top++;
            } else if (t_a >= 0.0) {
                stack_node[top] = node.a;
                stack_t[top] = t_a;
                top++;
            } else if (t_b >= 0.0) {
                stack_node[top] = node.b;
                stack_t[top] = t_b;
                top++;
            }
        }
    }
    return best;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= view.width || id.y >= view.height) { return; }
    hits[id.y * view.width + id.x] = first_hit(camera_ray(id.x, id.y), view.t_min);
}
