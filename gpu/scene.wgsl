// The scene on the graphics processor: its tables (the ones of src/gpu/tables.h), the
// rays of the camera, the first triangle a ray meets and what the surface is like there.
// Follows gpu::camera_ray, gpu::first_hit and gpu::surface_hit (src/gpu/tables.cpp) step
// by step. Needs rng.wgsl, formula.wgsl and the formulas before it, and the constant
// STACK_SIZE (see scene_constants); the shader that comes after says what is computed for
// each pixel.

const LEAF = 0x80000000u;
const NOTHING = 0xffffffffu;
const FAR = 3.0e38;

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
struct FirstHit { t: f32, triangle: u32, u: f32, v: f32, material: u32, part: u32 }
struct SurfaceHit {
    t: f32, triangle: u32, material: u32, front: u32,
    point: vec3f,
    normal: vec3f,
    local: vec3f,
}
struct Corners { n0: vec3f, smoothed: u32, n1: vec3f, unused: u32, n2: vec3f, unused2: u32 }
struct Material {
    albedo: vec3f, kind: u32,
    bump: u32, bump_step: f32, texture: u32, photo: u32,
    photo_at: u32, specular: f32, specular_power: f32, flakes: f32,
    flake_color: vec3f, flake_size: f32,
    flake_spread: f32, flake_power: f32, shine: f32, fresnel: f32,
    roughness: f32, ior: f32,
}
// The sun, the fog and the sizes of the tables that may be empty.
struct Lighting {
    sun_direction: vec3f, sun_radius: f32,
    sun_u: vec3f, part_count: u32,
    sun_v: vec3f, lamp_count: u32,
    sun_light: vec3f, fog_on: u32,
    fog_color: vec3f, fog_density: f32,
    fog_ambient: vec3f, fog_height: f32,
    fog_base: f32, fog_anisotropy: f32, fog_range: f32, epsilon: f32,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(3) var<storage, read> parts: array<Part>;
@group(0) @binding(5) var<storage, read> code: array<Instr>;
@group(0) @binding(6) var<storage, read> programs: array<Program>;
@group(0) @binding(7) var<storage, read> regions: array<Region>;
@group(0) @binding(8) var<storage, read> surfaces: array<Surface>;
@group(0) @binding(9) var<storage, read> surface_regions: array<u32>;
@group(0) @binding(10) var<storage, read> curves: array<CurveRange>;
@group(0) @binding(11) var<storage, read> curve_points: array<vec2f>;
@group(0) @binding(12) var<storage, read> images: array<ImageRange>;
@group(0) @binding(13) var<storage, read> pixels: array<f32>;
@group(0) @binding(14) var<storage, read> corners: array<Corners>;
@group(0) @binding(15) var<storage, read> materials: array<Material>;
@group(0) @binding(16) var<uniform> lighting: Lighting;

// The ray of a sample of a pixel; `rng` is left with the random numbers that follow.
fn camera_ray(i: u32, j: u32, rng: ptr<function, Rng>) -> Ray {
    *rng = rng_start(view.sample, j * view.width + i);
    var du = random_float(rng);
    var dv = random_float(rng);
    if (view.sample < view.grid * view.grid) {
        // The squares of the grid are taken in an order that jumps all over the pixel.
        let square = view.sample * 7919u % (view.grid * view.grid);
        du = (f32(square % view.grid) + du) / f32(view.grid);
        dv = (f32(square / view.grid) + dv) / f32(view.grid);
    }
    let target_point = view.pixel00 + (f32(i) + du) * view.pixel_du + (f32(j) + dv) * view.pixel_dv;
    var origin = view.look_from;
    if (view.lens_radius > 0.0) {
        var x: f32;
        var y: f32;
        loop {
            x = 2.0 * random_float(rng) - 1.0;
            y = 2.0 * random_float(rng) - 1.0;
            if (x * x + y * y < 1.0) { break; }
        }
        origin = origin + view.lens_radius * (x * view.lens_u + y * view.lens_v);
    }
    // Each sample is taken at its own moment of the exposure, spread evenly.
    let time = (f32(view.sample * 7919u % view.samples) + random_float(rng)) / f32(view.samples) - 0.5;
    return Ray(origin, target_point - origin, time);
}

fn turned(v: vec3f, axis: vec3f, angle: f32) -> vec3f {
    let c = cos(angle);
    let s = sin(angle);
    return c * v + s * cross(axis, v) + ((1.0 - c) * dot(axis, v)) * axis;
}

// Distance at which the ray enters the box, or -1 if it misses it between t_min and t_max.
fn enters(index: u32, origin: vec3f, inv_dir: vec3f, t_min_in: f32, t_max_in: f32) -> f32 {
    // The three slabs at once; a distance that is not a number (ray in the plane of a
    // side) changes nothing, as in the processor's loop.
    let t0 = (nodes[index].lo - origin) * inv_dir;
    let t1 = (nodes[index].hi - origin) * inv_dir;
    let backwards = inv_dir < vec3f(0.0);
    let near = select(t0, t1, backwards);
    let far = select(t1, t0, backwards);
    var t_min = t_min_in;
    var t_max = t_max_in;
    t_min = select(t_min, near.x, near.x > t_min);
    t_min = select(t_min, near.y, near.y > t_min);
    t_min = select(t_min, near.z, near.z > t_min);
    t_max = select(t_max, far.x, far.x < t_max);
    t_max = select(t_max, far.y, far.y < t_max);
    t_max = select(t_max, far.z, far.z < t_max);
    if (t_max < t_min) { return -1.0; }
    return t_min;
}

fn unit(v: vec3f) -> vec3f { return (1.0 / sqrt(dot(v, v))) * v; }

// The ray as seen by a part at rest (its time is kept).
fn to_rest(p: u32, ray: Ray) -> Ray {
    let part = parts[p];
    var origin = ray.origin;
    var direction = ray.direction;
    if (part.moving != 0u) {
        origin = origin - ray.time * part.shift;
        if (part.angle != 0.0) {
            origin = part.center + turned(origin - part.center, part.axis, -part.angle * ray.time);
            direction = turned(direction, part.axis, -part.angle * ray.time);
        }
    }
    return Ray(origin, direction, ray.time);
}

fn first_hit(ray: Ray, t_min: f32) -> FirstHit {
    var best = FirstHit(FAR, NOTHING, 0.0, 0.0, NOTHING, 0u);
    var stack_node: array<u32, STACK_SIZE>;
    var stack_t: array<f32, STACK_SIZE>;
    for (var p = 0u; p < lighting.part_count; p++) {
        let part = parts[p];
        if (part.root == NOTHING) { continue; }
        let rest = to_rest(p, ray);
        let origin = rest.origin;
        let direction = rest.direction;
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
                        material = material_at(surface, origin + t * direction);
                        if (material == NOTHING) { continue; }  // hole: the ray goes through
                    }
                    best = FirstHit(t, k, u, v, material, p);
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

// Height of the relief of a material at the point p.
fn relief(program: u32, p: vec3f) -> f32 { return formula(program, p).x; }

// Normal n tilted by the relief around the point p, for a ray arriving along `dir`.
fn bumped_normal(program: u32, e: f32, p: vec3f, n: vec3f, dir: vec3f) -> vec3f {
    let h = relief(program, p);
    var slope = vec3f((relief(program, p + vec3f(e, 0.0, 0.0)) - h) / e,
                      (relief(program, p + vec3f(0.0, e, 0.0)) - h) / e,
                      (relief(program, p + vec3f(0.0, 0.0, e)) - h) / e);
    slope = slope - dot(slope, n) * n;  // keep only the slope along the surface
    let tilted = n - slope;
    if (!(dot(tilted, tilted) > 1e-12)) { return n; }
    let b = unit(tilted);
    return select(n, b, dot(b, dir) < 0.0);  // never tilted away from the viewer
}

fn surface_hit(ray: Ray, t_min: f32) -> SurfaceHit {
    let first = first_hit(ray, t_min);
    var hit = SurfaceHit(first.t, first.triangle, first.material, 0u, vec3f(0.0), vec3f(0.0), vec3f(0.0));
    if (first.triangle == NOTHING) { return hit; }

    let part = parts[first.part];
    let rest = to_rest(first.part, ray);
    let p0 = triangles[first.triangle].p0;
    let geometric = unit(cross(triangles[first.triangle].p1 - p0, triangles[first.triangle].p2 - p0));
    var n = geometric;
    let c = corners[first.triangle];
    if (c.smoothed != 0u) {
        let interp = (1.0 - first.u - first.v) * c.n0 + first.u * c.n1 + first.v * c.n2;
        if (dot(interp, interp) > 1e-12) { n = unit(interp); }
    }
    let front = dot(rest.direction, geometric) < 0.0;
    // The smoothed normal is put on the side the ray comes from; where it still looks
    // away from the ray (grazing hits), the true normal of the triangle is used.
    let facing = select(-geometric, geometric, front);
    if (dot(n, facing) < 0.0) { n = -n; }
    if (dot(rest.direction, n) >= 0.0) { n = facing; }
    let m = materials[first.material];
    if (m.bump != NOTHING) {
        n = bumped_normal(m.bump, m.bump_step, rest.origin + first.t * rest.direction, n, unit(rest.direction));
    }
    // Back to the world, for a part that moves.
    if (part.moving != 0u && part.angle != 0.0) { n = turned(n, part.axis, part.angle * ray.time); }
    hit.front = u32(front);
    hit.local = rest.origin + first.t * rest.direction;
    hit.point = ray.origin + first.t * ray.direction;
    hit.normal = n;
    return hit;
}
