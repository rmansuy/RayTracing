// The machine that computes the formulas of the scene file (core/formula.h), and the
// regions of the surfaces. Follows gpu::run_program and gpu::material_at
// (src/gpu/tables.cpp) step by step. The tables it reads are declared with the others,
// in the shader that uses it.

const MAX_STACK = 64;
const MAX_SLOTS = 256;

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

// How many values each builtin takes, in the order of expr::BuiltinId.
fn builtin_args(id: u32) -> i32 {
    switch id {
        case 3u, 12u, 13u, 14u, 15u, 21u, 25u { return 2; }
        case 16u, 22u, 23u, 24u, 27u, 28u { return 3; }
        default { return 1; }
    }
}

fn call_builtin(id: u32, a: f32, b: f32, c: f32) -> f32 {
    switch id {
        case 0u { return abs(a); }
        case 1u { return sqrt(a); }
        case 2u { return a * a; }
        case 3u { return power(a, b); }
        case 4u { return exp(a); }
        case 5u { return log(a); }
        case 6u { return sin(a); }
        case 7u { return cos(a); }
        case 8u { return tan(a); }
        case 9u { return asin(a); }
        case 10u { return acos(a); }
        case 11u { return atan(a); }
        case 12u { return atan2(a, b); }
        case 13u { return sqrt(a * a + b * b); }
        case 14u { return min(a, b); }
        case 15u { return max(a, b); }
        case 16u { return min(max(a, b), c); }
        case 17u { return floor(a); }
        case 18u { return ceil(a); }
        case 19u { return sign(a) * floor(abs(a) + 0.5); }
        case 20u { return sign(a); }
        case 21u {
            let p = power(abs(a), b);
            return select(p, -p, a < 0.0);
        }
        case 22u {
            let t = min(max((c - a) / (b - a), 0.0), 1.0);
            return t * t * (3.0 - 2.0 * t);
        }
        case 23u { return a + (b - a) * c; }
        case 24u { return select(c, b, a != 0.0); }
        case 25u { return a - b * floor(a / b); }
        case 26u { return a * 0.017453292519943295; }
        case 27u { return noise3(a, b, c); }
        case 28u { return fbm3(a, b, c); }
        default { return 0.0; }
    }
}

// What a formula works on: its table of values (the first ones hold its parameters) and
// its stack. Made once for each ray and lent to every formula: making them costs time.
struct Scratch { slots: array<f32, MAX_SLOTS>, st: array<f32, MAX_STACK> }

// Runs a formula on its table of values.
fn run_program(program: u32, scratch: ptr<function, Scratch>) {
    let p = programs[program];
    var sp = 0;
    for (var pc = p.first; pc < p.first + p.count; pc++) {
        let in = code[pc];
        switch in.op {
            case 0u { (*scratch).st[sp] = bitcast<f32>(in.arg); sp++; }
            case 1u { (*scratch).st[sp] = (*scratch).slots[in.arg]; sp++; }
            case 2u { sp--; (*scratch).slots[in.arg] = (*scratch).st[sp]; }
            case 3u { sp--; (*scratch).st[sp - 1] += (*scratch).st[sp]; }
            case 4u { sp--; (*scratch).st[sp - 1] -= (*scratch).st[sp]; }
            case 5u { sp--; (*scratch).st[sp - 1] *= (*scratch).st[sp]; }
            case 6u { sp--; (*scratch).st[sp - 1] /= (*scratch).st[sp]; }
            case 7u { sp--; (*scratch).st[sp - 1] = power((*scratch).st[sp - 1], (*scratch).st[sp]); }
            case 8u { (*scratch).st[sp - 1] = -(*scratch).st[sp - 1]; }
            case 9u { (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] == 0.0); }
            case 10u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] < (*scratch).st[sp]); }
            case 11u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] > (*scratch).st[sp]); }
            case 12u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] <= (*scratch).st[sp]); }
            case 13u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] >= (*scratch).st[sp]); }
            case 14u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] == (*scratch).st[sp]); }
            case 15u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] != (*scratch).st[sp]); }
            case 16u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] != 0.0 && (*scratch).st[sp] != 0.0); }
            case 17u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] != 0.0 || (*scratch).st[sp] != 0.0); }
            case 18u {
                let args = builtin_args(in.arg);
                sp -= args;
                // Values past the ones the builtin takes are read but not used.
                (*scratch).st[sp] = call_builtin(in.arg, (*scratch).st[sp], (*scratch).st[min(sp + 1, MAX_STACK - 1)], (*scratch).st[min(sp + 2, MAX_STACK - 1)]);
                sp++;
            }
            case 19u { (*scratch).st[sp - 1] = spline(in.arg, (*scratch).st[sp - 1]); }
            case 20u {
                sp--;
                let c = picture_at(in.arg, (*scratch).st[sp - 1], (*scratch).st[sp]);
                (*scratch).st[sp - 1] = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;  // brightness
            }
            default {}
        }
    }
}

// Material of a surface with regions at the point p, or NOTHING for a hole.
fn material_at(surface: u32, p: vec3f, scratch: ptr<function, Scratch>) -> u32 {
    let s = surfaces[surface];
    // The point as it was before the object was put in its place.
    let d = p - s.offset;
    let z = s.sin_yaw * d.x + s.cos_yaw * d.z;
    let q = vec3f(s.cos_yaw * d.x - s.sin_yaw * d.z, d.y, select(z, -z, s.mirrored != 0u));
    for (var k = s.first; k < s.first + s.count; k++) {
        let region = regions[surface_regions[k]];
        (*scratch).slots[0] = q.x;
        (*scratch).slots[1] = q.y;
        (*scratch).slots[2] = q.z;
        run_program(region.program, scratch);
        if ((*scratch).slots[programs[region.program].results] != 0.0) { return region.material; }
    }
    return s.fallback;
}
