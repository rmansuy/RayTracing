// What the formulas of the scene file are made of (core/formula.h): power, noise, curves,
// pictures; and the regions of the surfaces, which follow gpu::material_at
// (src/gpu/tables.cpp). The formulas themselves come after this file, as the function
// formula(program, p): either translated into this language when the scene is loaded
// (src/gpu/formula_wgsl.h), or run one instruction at a time (formula_interpreter.wgsl).
// The tables read here are declared with the others, in scene.wgsl.

struct Instr { op: u32, arg: u32 }
struct Program { first: u32, count: u32, results: u32, slots: u32 }
struct Region { program: u32, material: u32 }
struct Surface {
    offset: vec3f, cos_yaw: f32,
    sin_yaw: f32, mirrored: u32, first: u32, count: u32,
    fallback: u32, opaque: u32,
}
struct CurveRange { first: u32, count: u32 }
struct ImageRange { first: u32, width: u32, height: u32, unused: u32 }

fn truth(b: bool) -> f32 { return select(0.0, 1.0, b); }

// Power as the processor computes it: negative numbers can be raised to whole powers.
fn power(x: f32, y: f32) -> f32 {
    if (y == 0.0) { return 1.0; }
    if (x > 0.0) { return pow(x, y); }
    if (x == 0.0) { return select(1.0 / x, 0.0, y > 0.0); }
    if (floor(y) != y) { return sqrt(x); }  // not a number
    let p = pow(-x, y);
    let half = 0.5 * y;
    return select(p, -p, floor(half) != half);
}

fn lattice_hash(x: i32, y: i32, z: i32) -> u32 {
    var h = (bitcast<u32>(x) * 0x8da6b343u) ^ (bitcast<u32>(y) * 0xd8163841u) ^ (bitcast<u32>(z) * 0xcb1ab31fu);
    h ^= h >> 13u;
    h *= 0x5bd1e995u;
    h ^= h >> 15u;
    return h;
}

fn lattice_gradient(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15u;
    let u = select(y, x, h < 8u);
    let v = select(select(z, x, h == 12u || h == 14u), y, h < 4u);
    return select(u, -u, (h & 1u) != 0u) + select(v, -v, (h & 2u) != 0u);
}

fn fade(t: f32) -> f32 { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
fn lerp(a: f32, b: f32, t: f32) -> f32 { return a + (b - a) * t; }

fn corner(i: vec3i, p: vec3f, d: vec3i) -> f32 {
    let c = i + d;
    let q = p - vec3f(d);
    return lattice_gradient(lattice_hash(c.x, c.y, c.z), q.x, q.y, q.z);
}

// A random number in 0..1 for the whole numbers n and seed (as expr::random_of).
fn mix_bits(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn random_of(n: f32, seed: f32) -> f32 {
    if (!(abs(n) < 1e9 && abs(seed) < 1e9)) { return 0.0; }
    let whole = bitcast<u32>(i32(floor(n)));
    let salt = bitcast<u32>(i32(floor(seed)));
    return f32(mix_bits(whole ^ mix_bits(salt + 0x9e3779b9u)) >> 8u) * (1.0 / 16777216.0);
}

fn noise3(x: f32, y: f32, z: f32) -> f32 {
    if (!(abs(x) < 1e9 && abs(y) < 1e9 && abs(z) < 1e9)) { return 0.0; }
    let f = floor(vec3f(x, y, z));
    let i = vec3i(f);
    let p = vec3f(x, y, z) - f;
    let u = fade(p.x);
    let v = fade(p.y);
    let w = fade(p.z);
    return lerp(lerp(lerp(corner(i, p, vec3i(0, 0, 0)), corner(i, p, vec3i(1, 0, 0)), u),
                     lerp(corner(i, p, vec3i(0, 1, 0)), corner(i, p, vec3i(1, 1, 0)), u), v),
                lerp(lerp(corner(i, p, vec3i(0, 0, 1)), corner(i, p, vec3i(1, 0, 1)), u),
                     lerp(corner(i, p, vec3i(0, 1, 1)), corner(i, p, vec3i(1, 1, 1)), u), v), w);
}

fn fbm3(x_in: f32, y_in: f32, z_in: f32) -> f32 {
    var x = x_in;
    var y = y_in;
    var z = z_in;
    var sum = 0.0;
    var amplitude = 0.5;
    for (var octave = 0; octave < 5; octave++) {
        sum += amplitude * noise3(x, y, z);
        x = x * 2.0 + 17.3;
        y = y * 2.0 + 5.1;
        z = z * 2.0 + 9.7;
        amplitude *= 0.5;
    }
    return sum / 0.96875;
}

fn curve_slope(first: u32, n: i32, k: i32) -> f32 {
    let a = curve_points[first + u32(max(k - 1, 0))];
    let b = curve_points[first + u32(min(k + 1, n - 1))];
    return (b.y - a.y) / (b.x - a.x);
}

// Smooth curve through the control points (cubic Hermite / Catmull-Rom).
fn spline(curve: u32, x: f32) -> f32 {
    let first = curves[curve].first;
    let n = i32(curves[curve].count);
    let head = curve_points[first];
    let tail = curve_points[first + u32(n - 1)];
    if (x <= head.x) { return head.y; }
    if (x >= tail.x) { return tail.y; }
    var i = 0;
    while (x > curve_points[first + u32(i + 1)].x) { i++; }
    let p0 = curve_points[first + u32(i)];
    let p1 = curve_points[first + u32(i + 1)];
    let h = p1.x - p0.x;
    let t = (x - p0.x) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * p0.y + (t3 - 2.0 * t2 + t) * h * curve_slope(first, n, i) +
           (-2.0 * t3 + 3.0 * t2) * p1.y + (t3 - t2) * h * curve_slope(first, n, i + 1);
}

fn wrapped(i: f32, n: i32) -> u32 { return u32((i32(i) % n + n) % n); }

fn pixel(range: ImageRange, x: u32, y: u32) -> vec3f {
    let at = range.first + (y * range.width + x) * 3u;
    return vec3f(pixels[at], pixels[at + 1u], pixels[at + 2u]);
}

// Color of the endlessly repeated picture at (u, v), smoothed between pixels.
fn picture_at(image: u32, u: f32, v: f32) -> vec3f {
    if (!(abs(u) < 1e9 && abs(v) < 1e9)) { return vec3f(0.0); }
    let range = images[image];
    let width = i32(range.width);
    let height = i32(range.height);
    let x = (u - floor(u)) * f32(width) - 0.5;
    let y = (v - floor(v)) * f32(height) - 0.5;
    let fx = floor(x);
    let fy = floor(y);
    let tx = x - fx;
    let ty = y - fy;
    let x0 = wrapped(fx, width);
    let x1 = wrapped(fx + 1.0, width);
    let y0 = wrapped(fy, height);
    let y1 = wrapped(fy + 1.0, height);
    return (1.0 - ty) * ((1.0 - tx) * pixel(range, x0, y0) + tx * pixel(range, x1, y0)) +
           ty * ((1.0 - tx) * pixel(range, x0, y1) + tx * pixel(range, x1, y1));
}

fn signed_power(a: f32, b: f32) -> f32 {
    let p = power(abs(a), b);
    return select(p, -p, a < 0.0);
}

fn smooth_step(a: f32, b: f32, x: f32) -> f32 {
    let t = min(max((x - a) / (b - a), 0.0), 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn round_away(a: f32) -> f32 { return sign(a) * floor(abs(a) + 0.5); }

fn brightness(c: vec3f) -> f32 { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }

// Material of a surface with regions at the point p, or NOTHING for a hole.
fn material_at(surface: u32, p: vec3f) -> u32 {
    let s = surfaces[surface];
    // The point as it was before the object was put in its place.
    let d = p - s.offset;
    let z = s.sin_yaw * d.x + s.cos_yaw * d.z;
    let q = vec3f(s.cos_yaw * d.x - s.sin_yaw * d.z, d.y, select(z, -z, s.mirrored != 0u));
    for (var k = s.first; k < s.first + s.count; k++) {
        let region = regions[surface_regions[k]];
        if (formula(region.program, q).x != 0.0) { return region.material; }
    }
    return s.fallback;
}
