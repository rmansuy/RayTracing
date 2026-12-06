// For one sample of every pixel: the light sent back by the first surface the ray of the
// camera meets, lit by the sun and the lamps with their shadows. Follows
// gpu::transmittance and gpu::direct_light (src/gpu/tables.cpp) step by step. Needs
// rng.wgsl, formula.wgsl and scene.wgsl before it.

const DIFFUSE = 0u;
const METAL = 1u;
const GLASS = 2u;
const THIN_GLASS = 3u;
const PAINT = 4u;
const LIGHT = 5u;

struct Lamp {
    position: vec3f, radius: f32,
    power: vec3f, spot: u32,
    direction: vec3f, cos_inner: f32,
    shift: vec3f, cos_outer: f32,
    cut: u32, cut_low: f32, cut_high: f32,
}

@group(0) @binding(17) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(18) var<storage, read_write> lights: array<vec4f>;

fn brightest(c: vec3f) -> f32 { return max(c.x, max(c.y, c.z)); }

// Share of the light (per color) that gets through along the ray between t_min and
// t_max: nothing behind something opaque, tinted by the glass that is crossed.
fn transmittance(ray: Ray, t_min: f32, t_max: f32, scratch: ptr<function, Scratch>) -> vec3f {
    var through = vec3f(1.0);
    var stack: array<u32, STACK_SIZE>;
    for (var p = 0u; p < lighting.part_count; p++) {
        if (parts[p].root == NOTHING || parts[p].shadow == 0u) { continue; }
        let rest = to_rest(p, ray);
        let origin = rest.origin;
        let direction = rest.direction;
        let inv_dir = vec3f(1.0) / direction;

        // Every triangle on the way counts, in any order.
        stack[0] = parts[p].root;
        var top = 1;
        while (top > 0) {
            top--;
            let index = stack[top];
            if (enters(index, origin, inv_dir, t_min, t_max) < 0.0) { continue; }
            let node = nodes[index];
            if ((node.b & LEAF) == 0u) {
                stack[top] = node.a;
                top++;
                stack[top] = node.b;
                top++;
                continue;
            }
            let end = node.a + (node.b & ~LEAF);
            for (var k = node.a; k < end; k++) {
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
                if (!(t > t_min && t < t_max)) { continue; }
                var material = triangles[k].material;
                let surface = triangles[k].surface;
                if (surface != NOTHING) {
                    // Whatever region the point is in, it stops the light: no formula to run.
                    if (surfaces[surface].opaque != 0u) { return vec3f(0.0); }
                    material = material_at(surface, origin + t * direction, scratch);
                    if (material == NOTHING) { continue; }
                }
                // Glass and lights do not stop the light; glass tints it.
                let kind = materials[material].kind;
                if (kind != GLASS && kind != THIN_GLASS && kind != LIGHT) { return vec3f(0.0); }
                if (kind != LIGHT) { through *= materials[material].albedo; }
            }
        }
        if (brightest(through) <= 0.0) { return through; }
    }
    return through;
}

// Light let through from `origin` towards a light (unit vector), up to `distance`.
fn visibility(origin: vec3f, towards: vec3f, time: f32, distance: f32, scratch: ptr<function, Scratch>) -> vec3f {
    return transmittance(Ray(origin, towards, time), lighting.epsilon, distance, scratch);
}

fn fog_density_at(y: f32) -> f32 {
    if (lighting.fog_height > 0.0) { return lighting.fog_density * exp(-(y - lighting.fog_base) / lighting.fog_height); }
    return lighting.fog_density;
}

// Fog met along `distance_in` meters from o in the unit direction d.
fn fog_optical_depth(o: vec3f, d: vec3f, distance_in: f32) -> f32 {
    let distance = min(distance_in, lighting.fog_range);
    if (lighting.fog_height <= 0.0) { return lighting.fog_density * distance; }
    let k = d.y / lighting.fog_height;
    let start = fog_density_at(o.y);
    if (abs(k * distance) < 1e-6) { return start * distance; }
    return start * (1.0 - exp(-k * distance)) / k;
}

fn fog_transmittance(o: vec3f, d: vec3f, distance: f32) -> f32 {
    if (lighting.fog_on == 0u) { return 1.0; }
    return exp(-fog_optical_depth(o, d, distance));
}

// Share of the lamp's light sent in the direction `out` (unit vector).
fn beam(k: u32, out: vec3f) -> f32 {
    let lamp = lamps[k];
    var share = 1.0;
    if (lamp.spot != 0u) {
        let c = dot(out, lamp.direction);
        if (c <= lamp.cos_outer) { return 0.0; }
        if (c < lamp.cos_inner) {
            let s = (c - lamp.cos_outer) / (lamp.cos_inner - lamp.cos_outer);
            share = s * s * (3.0 - 2.0 * s);
        }
    }
    if (lamp.cut != 0u) {
        if (out.y >= lamp.cut_high) { return 0.0; }
        if (out.y > lamp.cut_low) {
            let s = (lamp.cut_high - out.y) / (lamp.cut_high - lamp.cut_low);
            share *= s * s * (3.0 - 2.0 * s);
        }
    }
    return share;
}

// Color of the material at the point p of the object at rest.
fn color_at(material: u32, p: vec3f, scratch: ptr<function, Scratch>) -> vec3f {
    let m = materials[material];
    var c = m.albedo;
    if (m.texture != NOTHING) { c = relief(m.texture, p, scratch) * c; }
    if (m.photo != NOTHING) {
        relief(m.photo_at, p, scratch);
        let at = programs[m.photo_at].results;
        c = c * picture_at(m.photo, (*scratch).slots[at], (*scratch).slots[at + 1u]);
    }
    return c;
}

fn flake_random(i: vec3i, salt: i32) -> f32 {
    return f32(lattice_hash(i.x + salt, i.y - salt, i.z ^ salt)) * (2.0 / 4294967295.0) - 1.0;
}

// Direction of the metal flake found at the point p (one flake per small cube of space).
fn flake_normal(material: u32, p: vec3f, n: vec3f) -> vec3f {
    let i = vec3i(floor(p / materials[material].flake_size));
    return unit(n + materials[material].flake_spread * vec3f(flake_random(i, 101), flake_random(i, 2003), flake_random(i, 30011)));
}

// What a matte surface makes of the light arriving on it.
struct Received { light: vec3f, highlight: vec3f }

// Light `in` arriving from the unit direction `towards`, already shadowed.
fn receive(r: ptr<function, Received>, hit: SurfaceHit, dir: vec3f, towards: vec3f, facing: f32, in: vec3f) {
    let m = materials[hit.material];
    (*r).light += facing * in;
    let halfway = unit(towards - dir);
    if (m.specular > 0.0) {
        (*r).highlight += (m.specular * power(max(0.0, dot(hit.normal, halfway)), m.specular_power)) * in;
    }
    if (m.flakes > 0.0) {
        let aligned = max(0.0, dot(flake_normal(hit.material, hit.local, hit.normal), halfway));
        (*r).highlight += (m.flakes * power(aligned, m.flake_power)) * (m.flake_color * in);
    }
}

fn direct_light(ray: Ray, rng: ptr<function, Rng>, scratch: ptr<function, Scratch>) -> vec4f {
    let hit = surface_hit(ray, lighting.epsilon, scratch);
    if (hit.triangle == NOTHING) { return vec4f(0.0); }
    let m = materials[hit.material];
    if (m.kind == LIGHT) { return vec4f(m.albedo, 1.0); }
    if (m.kind != DIFFUSE && m.kind != PAINT) { return vec4f(0.0, 0.0, 0.0, 1.0); }

    let dir = unit(ray.direction);
    let n = hit.normal;
    let origin = hit.point + lighting.epsilon * n;
    let albedo = color_at(hit.material, hit.local, scratch);
    let gain = brightest(albedo);
    var received = Received(vec3f(0.0), vec3f(0.0));

    // The sun, aimed at a random point of its disc.
    let facing_sun = dot(n, lighting.sun_direction);
    if (facing_sun > 0.0 && brightest(lighting.sun_light) > 0.0) {
        var dx: f32;
        var dy: f32;
        loop {
            dx = 2.0 * random_float(rng) - 1.0;
            dy = 2.0 * random_float(rng) - 1.0;
            if (dx * dx + dy * dy < 1.0) { break; }
        }
        let towards_sun = unit(lighting.sun_direction + lighting.sun_radius * (dx * lighting.sun_u + dy * lighting.sun_v));
        let sun = (fog_transmittance(origin, towards_sun, FAR) * lighting.sun_light) *
                  visibility(origin, towards_sun, ray.time, FAR, scratch);
        if (brightest(sun) > 0.0) { receive(&received, hit, dir, lighting.sun_direction, facing_sun, sun); }
    }
    // Every lamp, aimed at a random point of its ball.
    for (var k = 0u; k < lighting.lamp_count; k++) {
        let lamp = lamps[k];
        var ball: vec3f;
        loop {
            let bx = 2.0 * random_float(rng) - 1.0;
            let by = 2.0 * random_float(rng) - 1.0;
            let bz = 2.0 * random_float(rng) - 1.0;
            ball = vec3f(bx, by, bz);
            if (dot(ball, ball) < 1.0) { break; }
        }
        let to_lamp = lamp.position + ray.time * lamp.shift + lamp.radius * ball - origin;
        let distance = sqrt(dot(to_lamp, to_lamp));
        if (distance < 1e-6) { continue; }
        let towards = (1.0 / distance) * to_lamp;
        let facing = dot(n, towards);
        if (facing <= 0.0) { continue; }
        var share = beam(k, -towards) / max(distance * distance, lamp.radius * lamp.radius);
        if (share <= 0.0) { continue; }
        // Lamps too far or too weak to matter here are not tested for shadows.
        if (facing * share * brightest(lamp.power) * gain < 1e-4) { continue; }
        share *= fog_transmittance(origin, towards, distance);
        let in = (share * lamp.power) * visibility(origin, towards, ray.time, distance - lamp.radius, scratch);
        if (brightest(in) > 0.0) { receive(&received, hit, dir, towards, facing, in); }
    }

    var color = albedo * received.light + received.highlight;
    if (m.kind == PAINT) {
        // The varnish keeps its share of the light for the reflection (not followed yet).
        let cos_theta = min(max(dot(-dir, n), 0.0), 1.0);
        let kr = m.shine + m.fresnel * (1.0 - m.shine) * power(1.0 - cos_theta, 5.0);
        color = (1.0 - kr) * color;
    }
    return vec4f(color, 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= view.width || id.y >= view.height) { return; }
    var rng: Rng;
    var scratch: Scratch;
    let ray = camera_ray(id.x, id.y, &rng);
    lights[id.y * view.width + id.x] = direct_light(ray, &rng, &scratch);
}
