// For one sample of every pixel: the light that comes back along the ray of the camera,
// added to the sums of the pixel together with what the ray first met (the guides of the
// removal of the grain).
// The whole path tracer: surfaces lit by the sun and the lamps with their shadows,
// reflections, glass, sky, bounces between matte surfaces, fog. Follows gpu::trace
// (src/gpu/tracer.cpp) and gpu::transmittance (src/gpu/tables.cpp) step by step. Needs
// rng.wgsl, formula.wgsl, the formulas and scene.wgsl before it, and the constant
// MAX_DEPTH (longest chain of rays).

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

// The sky and the limits of the tracing.
struct Tracing {
    fill: vec3f, max_depth: u32,
    sun_color: vec3f, sun_glow: f32,
    sun_size: f32, min_contribution: f32, bounce_limit: f32, bounces: u32,
    sky_program: u32, sky_first: u32, sky_width: u32, sky_height: u32,
    sky_rotation: f32, sky_strength: f32, sky_limit: f32, lamp_rays: u32,
}

@group(0) @binding(17) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(18) var<storage, read_write> lights: array<vec4f>;
@group(0) @binding(19) var<uniform> tracing: Tracing;

// What a camera ray first meets, and what the samples of a pixel add up to (see Seen
// and Sums in src/gpu/tables.h).
struct Seen { albedo: vec3f, surface: f32, normal: vec3f, depth: f32, position: vec3f }
struct Sums {
    light: vec3f, brightness: f32,
    albedo: vec3f, brightness2: f32,
    normal: vec3f, on_surface: f32,
    position: vec3f, depth: f32,
}
@group(0) @binding(20) var<storage, read_write> sums: array<Sums>;

const PI = 3.14159265358979323846;

fn brightest(c: vec3f) -> f32 { return max(c.x, max(c.y, c.z)); }

// Share of the light (per color) that gets through along the ray between t_min and
// t_max: nothing behind something opaque, tinted by the glass that is crossed.
fn transmittance(ray: Ray, t_min: f32, t_max: f32) -> vec3f {
    var through = vec3f(1.0);
    var stack: array<u32, STACK_SIZE>;
    for (var p = 0u; p < lighting.part_count; p++) {
        if (parts[p].root == NOTHING || parts[p].shadow == 0u) { continue; }
        let rest = to_rest(p, ray);
        let origin = rest.origin;
        let direction = rest.direction;
        let inv_dir = vec3f(1.0) / direction;

        // Every triangle on the way counts, in any order.
        // Only the boxes the ray goes through are put on the stack.
        if (enters(parts[p].root, origin, inv_dir, t_min, t_max) < 0.0) { continue; }
        stack[0] = parts[p].root;
        var top = 1;
        while (top > 0) {
            top--;
            let node = nodes[stack[top]];
            if ((node.b & LEAF) == 0u) {
                if (enters(node.a, origin, inv_dir, t_min, t_max) >= 0.0) {
                    stack[top] = node.a;
                    top++;
                }
                if (enters(node.b, origin, inv_dir, t_min, t_max) >= 0.0) {
                    stack[top] = node.b;
                    top++;
                }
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
                    material = material_at(surface, origin + t * direction);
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
fn visibility(origin: vec3f, towards: vec3f, time: f32, distance: f32) -> vec3f {
    return transmittance(Ray(origin, towards, time), lighting.epsilon, distance);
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
    // Written as the difference of the densities at both ends: in single precision,
    // start * (1 - exp(-k * distance)) would be 0 * infinity for a ray coming down from far above.
    return (start - fog_density_at(o.y + d.y * distance)) / k;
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

// Henyey-Greenstein: share of the light scattered by an angle whose cosine is c.
fn fog_phase(c: f32) -> f32 {
    let g = lighting.fog_anisotropy;
    let denom = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (4.0 * PI * denom * sqrt(denom));
}

// ---- Sky ----

fn sky_pixel(x: i32, y: i32) -> vec3f {
    let at = tracing.sky_first + (u32(y) * tracing.sky_width + u32(x)) * 3u;
    return vec3f(pixels[at], pixels[at + 1u], pixels[at + 2u]);
}

// The photo of the sky is a panorama: its width covers a full turn, its height goes from
// straight up to straight down.
fn sky_photo(d: vec3f) -> vec3f {
    let width = i32(tracing.sky_width);
    let height = i32(tracing.sky_height);
    let turn = (atan2(d.z, d.x) - tracing.sky_rotation) / (2.0 * PI);
    let fx = (turn - floor(turn)) * f32(width) - 0.5;
    let fy = (0.5 - asin(min(max(d.y, -1.0), 1.0)) / PI) * f32(height) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    var c = vec3f(0.0);
    for (var j = 0; j < 2; j++) {
        let y = clamp(y0 + j, 0, height - 1);
        for (var i = 0; i < 2; i++) {
            let x = ((x0 + i) % width + width) % width;
            c += (select(1.0 - tx, tx, i == 1) * select(1.0 - ty, ty, j == 1)) * sky_pixel(x, y);
        }
    }
    return min(tracing.sky_strength * c, vec3f(tracing.sky_limit));
}

// Color of the sky in the unit direction `dir`; the sun itself is only shown to the rays
// that come straight from the camera or from mirror-like reflections.
fn sky_color(dir: vec3f, with_sun: bool) -> vec3f {
    var c: vec3f;
    if (tracing.sky_program == NOTHING) {
        c = sky_photo(dir);
    } else {
        c = max(formula(tracing.sky_program, dir), vec3f(0.0));
    }
    if (with_sun) {
        let facing = dot(dir, lighting.sun_direction);
        if (facing > 0.0) { c += (tracing.sun_glow * power(facing, tracing.sun_size)) * tracing.sun_color; }
    }
    return c;
}

// ---- Materials ----

// Color of the material at the point p of the object at rest.
fn color_at(material: u32, p: vec3f) -> vec3f {
    let m = materials[material];
    var c = m.albedo;
    if (m.texture != NOTHING) { c = formula(m.texture, p).x * c; }
    if (m.photo != NOTHING) {
        let at = formula(m.photo_at, p);
        c = c * picture_at(m.photo, at.x, at.y);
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

// A ray's place in the chain of rays that started at the camera.
struct Place { depth: u32, bounces: u32, weight: f32 }

// A ray to follow from a surface, and what becomes of the light it finds: the surface
// sends back the share `weight` of it, once limited to `limit`. `wanted` false: no ray.
struct Branch { ray: Ray, place: Place, weight: vec3f, limit: f32, wanted: bool }

// What a surface sends back: light known at once and at most two rays to follow.
struct Scatter { light: vec3f, count: i32, branches: array<Branch, 2> }

fn no_branch() -> Branch {
    return Branch(Ray(vec3f(0.0), vec3f(0.0), 0.0), Place(0u, 0u, 0.0), vec3f(1.0), FAR, false);
}

fn nothing_back() -> Scatter { return Scatter(vec3f(0.0), 0, array<Branch, 2>(no_branch(), no_branch())); }

fn add_branch(out: ptr<function, Scatter>, branch: Branch) {
    if (branch.wanted) {
        (*out).branches[(*out).count] = branch;
        (*out).count++;
    }
}

// The surface sends back only the share `k` of all this.
fn scale(out: ptr<function, Scatter>, k: vec3f) {
    (*out).light *= k;
    for (var i = 0; i < (*out).count; i++) { (*out).branches[i].weight *= k; }
}

// One hit to shade.
struct Spot {
    time: f32,
    hit: SurfaceHit,
    place: Place,
    dir: vec3f,        // unit direction of the ray
    above: vec3f,      // the point, nudged out of the surface...
    below: vec3f,      // ...and into it
    cos_theta: f32,
    sharp: bool,       // nothing matte between the camera and this ray
}

fn mirrored(v: vec3f, n: vec3f) -> vec3f { return v - (2.0 * dot(v, n)) * n; }

fn bent(uv: vec3f, n: vec3f, eta_ratio: f32) -> vec3f {
    let cos_theta = min(dot(-uv, n), 1.0);
    let perp = eta_ratio * (uv + cos_theta * n);
    return perp + (-sqrt(abs(1.0 - dot(perp, perp)))) * n;
}

// Schlick's approximation: share of light reflected by glass at a given angle.
fn reflectance(cosine: f32, eta_ratio: f32) -> f32 {
    var r0 = (1.0 - eta_ratio) / (1.0 + eta_ratio);
    r0 = r0 * r0;
    return r0 + (1.0 - r0) * power(1.0 - cosine, 5.0);
}

// A unit vector perpendicular to n; the other one of the basis is cross(n, it).
fn basis_first(n: vec3f) -> vec3f {
    return unit(cross(select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9), n));
}

// Random direction above a surface, more often close to its normal n.
fn random_matte_direction(n: vec3f, rng: ptr<function, Rng>) -> vec3f {
    let a = basis_first(n);
    let b = cross(n, a);
    let r = sqrt(random_float(rng));
    let angle = 2.0 * PI * random_float(rng);
    return (r * cos(angle)) * a + (r * sin(angle)) * b + sqrt(max(0.0, 1.0 - r * r)) * n;
}

// Share of the facets of a rough surface (GGX) not hidden by others (Smith).
fn facets_visible(width2: f32, c: f32) -> f32 { return 2.0 * c / (c + sqrt(width2 + (1.0 - width2) * c * c)); }

// One more ray, if it can still change the pixel noticeably.
fn follow(s: Spot, origin: vec3f, direction: vec3f, share: f32) -> Branch {
    if (s.place.depth + 1u >= tracing.max_depth || s.place.weight * share < tracing.min_contribution) { return no_branch(); }
    return Branch(Ray(origin, direction, s.time), Place(s.place.depth + 1u, s.place.bounces, s.place.weight * share),
                  vec3f(1.0), FAR, true);
}

// Mirror-like bounce. With a roughness, the surface is made of tiny tilted mirrors
// (GGX): reflections blur, and stretch at grazing angles.
fn mirror(s: Spot, roughness: f32, share: f32, rng: ptr<function, Rng>) -> Branch {
    let n = s.hit.normal;
    if (roughness <= 0.0) {
        let reflected = mirrored(s.dir, n);
        if (dot(reflected, n) <= 0.0) { return no_branch(); }
        return follow(s, s.above, reflected, share);
    }
    let width = roughness * roughness;
    let width2 = width * width;
    let u1 = random_float(rng);
    let u2 = random_float(rng);
    let cos_tilt = sqrt((1.0 - u1) / (1.0 + (width2 - 1.0) * u1));
    let sin_tilt = sqrt(max(0.0, 1.0 - cos_tilt * cos_tilt));
    let tangent = basis_first(n);
    let bitangent = cross(n, tangent);
    let facet = (sin_tilt * cos(2.0 * PI * u2)) * tangent + (sin_tilt * sin(2.0 * PI * u2)) * bitangent + cos_tilt * n;
    let towards_eye = dot(-s.dir, facet);
    if (towards_eye <= 0.0) { return no_branch(); }
    let reflected = mirrored(s.dir, facet);
    let out = dot(reflected, n);
    let in = dot(-s.dir, n);
    if (out <= 0.0 || in <= 0.0) { return no_branch(); }
    let weight = min(2.0, facets_visible(width2, in) * facets_visible(width2, out) * towards_eye / (in * cos_tilt));
    var branch = follow(s, s.above, reflected, share * weight);
    if (branch.wanted) {
        branch.weight = vec3f(weight);
        branch.limit = tracing.bounce_limit;
    }
    return branch;
}

// What a surface makes of the light arriving on it.
struct Received { light: vec3f, highlight: vec3f }

// Light `in` arriving from the unit direction `towards`, already shadowed. `width2` < 0:
// on a matte surface; otherwise the glint on a glossy surface of that width.
fn receive(r: ptr<function, Received>, s: Spot, width2: f32, towards: vec3f, facing: f32, in: vec3f) {
    let n = s.hit.normal;
    if (width2 >= 0.0) {
        let seen = dot(-s.dir, n);
        let tilt = dot(n, unit(towards - s.dir));
        let spread = tilt * tilt * (width2 - 1.0) + 1.0;
        let facets = width2 / (PI * spread * spread);
        (*r).light += (facets * facets_visible(width2, seen) * facets_visible(width2, facing) / (4.0 * seen)) * in;
        return;
    }
    let m = materials[s.hit.material];
    (*r).light += facing * in;
    let halfway = unit(towards - s.dir);
    if (m.specular > 0.0) {
        (*r).highlight += (m.specular * power(max(0.0, dot(n, halfway)), m.specular_power)) * in;
    }
    if (m.flakes > 0.0) {
        let aligned = max(0.0, dot(flake_normal(s.hit.material, s.hit.local, n), halfway));
        (*r).highlight += (m.flakes * power(aligned, m.flake_power)) * (m.flake_color * in);
    }
}

// How much of the light coming from `towards` the surface sends back (as gpu::weigh);
// `gain` is the brightest color of a matte surface.
fn weigh(s: Spot, gain: f32, width2: f32, towards: vec3f, facing: f32) -> f32 {
    let n = s.hit.normal;
    if (width2 >= 0.0) {
        let seen = dot(-s.dir, n);
        let tilt = dot(n, unit(towards - s.dir));
        let spread = tilt * tilt * (width2 - 1.0) + 1.0;
        let facets = width2 / (PI * spread * spread);
        return facets * facets_visible(width2, seen) * facets_visible(width2, facing) / (4.0 * seen);
    }
    let m = materials[s.hit.material];
    let halfway = unit(towards - s.dir);
    var sent = facing * gain;
    if (m.specular > 0.0) { sent += m.specular * power(max(0.0, dot(n, halfway)), m.specular_power); }
    if (m.flakes > 0.0) {
        let aligned = max(0.0, dot(flake_normal(s.hit.material, s.hit.local, n), halfway));
        sent += m.flakes * power(aligned, m.flake_power) * brightest(m.flake_color);
    }
    return sent;
}

// A random point of the unit ball.
fn random_in_ball(rng: ptr<function, Rng>) -> vec3f {
    var ball: vec3f;
    loop {
        let bx = 2.0 * random_float(rng) - 1.0;
        let by = 2.0 * random_float(rng) - 1.0;
        let bz = 2.0 * random_float(rng) - 1.0;
        ball = vec3f(bx, by, bz);
        if (dot(ball, ball) < 1.0) { break; }
    }
    return ball;
}

// The point of the lamp k that lies at `ball` in its ball, seen from the surface (as gpu::aim).
struct Aim { towards: vec3f, facing: f32, distance: f32, share: f32, lit: bool }

fn aim(s: Spot, k: u32, gain: f32, ball: vec3f) -> Aim {
    let lamp = lamps[k];
    var a = Aim(vec3f(0.0), 0.0, 0.0, 0.0, false);
    let to_lamp = lamp.position + s.time * lamp.shift + lamp.radius * ball - s.above;
    a.distance = sqrt(dot(to_lamp, to_lamp));
    if (a.distance < 1e-6) { return a; }
    a.towards = (1.0 / a.distance) * to_lamp;
    a.facing = dot(s.hit.normal, a.towards);
    if (a.facing <= 0.0) { return a; }
    a.share = beam(k, -a.towards) / max(a.distance * a.distance, lamp.radius * lamp.radius);
    if (a.share <= 0.0) { return a; }
    // Lamps too far or too weak to matter here are not tested for shadows.
    a.lit = a.facing * a.share * brightest(lamp.power) * gain >= 1e-4;
    return a;
}

// The sun and every lamp lighting the surface, shadows and fog included. `gain`: the
// most the surface can send back of the light of a lamp (lamps too far or too weak to
// matter are skipped).
fn each_light(s: Spot, gain: f32, width2: f32, rng: ptr<function, Rng>) -> Received {
    let n = s.hit.normal;
    let origin = s.above;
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
                  visibility(origin, towards_sun, s.time, FAR);
        if (brightest(sun) > 0.0) { receive(&received, s, width2, lighting.sun_direction, facing_sun, sun); }
    }
    // Every lamp, aimed at a random point of its ball. With more lamps than lamp_rays,
    // they get their shadow ray by chance (as each_light of the engine).
    let rays = tracing.lamp_rays;
    let choose = rays > 0u && lighting.lamp_count > rays;
    // One random point of the unit ball serves all the lamps: random numbers are what
    // costs most here.
    var ball = vec3f(0.0);
    if (lighting.lamp_count > 0u) { ball = random_in_ball(rng); }
    var total = 0.0;
    if (choose) {
        for (var k = 0u; k < lighting.lamp_count; k++) {
            let a = aim(s, k, gain, ball);
            if (a.lit) { total += weigh(s, gain, width2, a.towards, a.facing) * a.share * brightest(lamps[k].power); }
        }
    }
    for (var k = 0u; k < lighting.lamp_count; k++) {
        let a = aim(s, k, gain, ball);
        if (!a.lit) { continue; }
        var share = a.share;
        if (choose) {
            let chance = min(1.0, f32(rays) * weigh(s, gain, width2, a.towards, a.facing) * share * brightest(lamps[k].power) / total);
            if (!(chance > 0.0)) { continue; }
            if (chance < 1.0) {
                if (random_float(rng) >= chance) { continue; }
                share /= chance;
            }
        }
        share *= fog_transmittance(origin, a.towards, a.distance);
        let in = (share * lamps[k].power) * visibility(origin, a.towards, s.time, a.distance - lamps[k].radius);
        if (brightest(in) > 0.0) { receive(&received, s, width2, a.towards, a.facing, in); }
    }
    return received;
}

// Glints of the sun and of the lamps on a rough glossy surface: what draws long trails
// of light on a wet road.
fn direct_gloss(s: Spot, roughness: f32, rng: ptr<function, Rng>) -> vec3f {
    if (dot(-s.dir, s.hit.normal) <= 0.0) { return vec3f(0.0); }
    let width = max(0.02, roughness * roughness);
    let width2 = width * width;
    return each_light(s, 1.0 / (PI * width2), width2, rng).light;
}

// Matte surface: sun and lamps, plus the light of the sky and of the surrounding
// objects, found by following one random ray.
fn shade_diffuse(s: Spot, rng: ptr<function, Rng>) -> Scatter {
    let albedo = color_at(s.hit.material, s.hit.local);
    let received = each_light(s, brightest(albedo), -1.0, rng);
    var light = received.light;

    var out = nothing_back();
    let weight = s.place.weight * brightest(albedo);
    if (s.place.bounces < tracing.bounces && s.place.depth + 1u < tracing.max_depth && weight >= tracing.min_contribution) {
        let direction = random_matte_direction(s.hit.normal, rng);
        add_branch(&out, Branch(Ray(s.above, direction, s.time), Place(s.place.depth + 1u, s.place.bounces + 1u, weight),
                                albedo, tracing.bounce_limit, true));
    } else {
        light += tracing.fill;
    }
    out.light = albedo * light + received.highlight;
    return out;
}

// Colored base under a varnish: reflects a little face-on, much more at grazing angles.
fn shade_paint(s: Spot, rng: ptr<function, Rng>) -> Scatter {
    let m = materials[s.hit.material];
    let kr = m.shine + m.fresnel * (1.0 - m.shine) * power(1.0 - s.cos_theta, 5.0);
    var out = shade_diffuse(s, rng);
    scale(&out, vec3f(1.0 - kr));
    if (s.sharp) {
        var reflection = mirror(s, m.roughness, kr, rng);
        reflection.weight *= vec3f(kr);
        add_branch(&out, reflection);
        if (m.roughness > 0.0) { out.light += kr * direct_gloss(s, m.roughness, rng); }
    }
    return out;
}

// Mirror tinted by the color, optionally blurred.
fn shade_metal(s: Spot, rng: ptr<function, Rng>) -> Scatter {
    let m = materials[s.hit.material];
    let tint = color_at(s.hit.material, s.hit.local);
    var out = nothing_back();
    add_branch(&out, mirror(s, m.roughness, brightest(tint), rng));
    if (s.sharp && m.roughness > 0.0) { out.light = direct_gloss(s, m.roughness, rng); }
    scale(&out, tint);
    return out;
}

// Window pane: the ray continues straight on, tinted, plus a reflection.
fn shade_thin_glass(s: Spot, rng: ptr<function, Rng>) -> Scatter {
    let m = materials[s.hit.material];
    let kr = reflectance(s.cos_theta, 1.0 / m.ior);
    var out = nothing_back();
    add_branch(&out, follow(s, s.below, s.dir, (1.0 - kr) * brightest(m.albedo)));
    scale(&out, (1.0 - kr) * m.albedo);
    if (s.sharp) {
        var reflection = mirror(s, 0.0, kr, rng);
        reflection.weight = vec3f(kr);
        add_branch(&out, reflection);
    }
    return out;
}

// Solid glass: the ray bends as it goes in or out, plus a reflection.
fn shade_glass(s: Spot, rng: ptr<function, Rng>) -> Scatter {
    let m = materials[s.hit.material];
    let eta_ratio = select(m.ior, 1.0 / m.ior, s.hit.front != 0u);
    let sin_theta = sqrt(1.0 - s.cos_theta * s.cos_theta);
    let tint = brightest(m.albedo);
    var out = nothing_back();
    if (eta_ratio * sin_theta > 1.0) {  // total internal reflection
        add_branch(&out, mirror(s, 0.0, tint, rng));
        scale(&out, m.albedo);
        return out;
    }
    // Both rays are followed, each with its physical weight.
    let kr = reflectance(s.cos_theta, eta_ratio);
    add_branch(&out, follow(s, s.below, bent(s.dir, s.hit.normal, eta_ratio), (1.0 - kr) * tint));
    scale(&out, vec3f(1.0 - kr));
    if (s.sharp) {
        var reflection = mirror(s, 0.0, kr * tint, rng);
        reflection.weight = vec3f(kr);
        add_branch(&out, reflection);
    }
    scale(&out, m.albedo);
    return out;
}

// What a ray finds, without the fog.
struct Found { surface: Scatter, distance: f32, met: bool, seen: Seen }

// `look`: also tells what the ray meets.
fn trace_clear(ray: Ray, place: Place, look: bool, rng: ptr<function, Rng>) -> Found {
    var seen = Seen(vec3f(0.0), 0.0, vec3f(0.0), 0.0, vec3f(0.0));
    let dir = unit(ray.direction);
    let sharp = place.bounces == 0u;
    let hit = surface_hit(ray, lighting.epsilon);
    if (hit.triangle == NOTHING) {
        var sky = nothing_back();
        sky.light = sky_color(dir, sharp);
        return Found(sky, FAR, false, seen);
    }
    let distance = hit.t * sqrt(dot(ray.direction, ray.direction));
    let n = hit.normal;
    if (look && materials[hit.material].kind != LIGHT) {
        seen = Seen(color_at(hit.material, hit.local), 1.0, n, distance, hit.point);
    }
    let spot = Spot(ray.time, hit, place, dir, hit.point + lighting.epsilon * n, hit.point - lighting.epsilon * n,
                    min(max(dot(-dir, n), 0.0), 1.0), sharp);
    var surface: Scatter;
    switch materials[hit.material].kind {
        case DIFFUSE { surface = shade_diffuse(spot, rng); }
        case PAINT { surface = shade_paint(spot, rng); }
        case METAL { surface = shade_metal(spot, rng); }
        case THIN_GLASS { surface = shade_thin_glass(spot, rng); }
        case GLASS { surface = shade_glass(spot, rng); }
        default {
            surface = nothing_back();
            surface.light = materials[hit.material].albedo;  // a light: always shows its color
        }
    }
    return Found(surface, distance, true, seen);
}

// A point of the fog chosen near the lamp k, and the light it would scatter back along
// the ray if nothing stood between it and the lamp (as gpu::aim_fog).
struct FogAim { p: vec3f, towards: vec3f, d: f32, share: f32, lit: bool }

fn aim_fog(k: u32, ray: Ray, dir: vec3f, length: f32, along_ray: f32) -> FogAim {
    let lamp = lamps[k];
    var a = FogAim(vec3f(0.0), vec3f(0.0), 0.0, 0.0, false);
    let center = lamp.position + ray.time * lamp.shift;
    let along = dot(center - ray.origin, dir);
    let off = ray.origin + along * dir - center;
    let away = max(sqrt(dot(off, off)), lamp.radius);
    let a0 = atan2(-along, away);
    let a1 = atan2(length - along, away);
    if (a1 - a0 < 1e-9) { return a; }
    let t = along + away * tan(a0 + (a1 - a0) * along_ray);
    a.p = ray.origin + t * dir;
    let to_lamp = center - a.p;
    a.d = sqrt(dot(to_lamp, to_lamp));
    if (a.d < 1e-6) { return a; }
    a.towards = (1.0 / a.d) * to_lamp;
    a.share = beam(k, -a.towards);
    if (a.share <= 0.0) { return a; }
    // light at p / chance of p: the 1/d^2 of the lamp cancels against the sampling.
    a.share *= fog_density_at(a.p.y) * fog_phase(dot(-a.towards, dir)) * (a1 - a0) / away *
               exp(-fog_optical_depth(ray.origin, dir, t) - fog_optical_depth(a.p, a.towards, a.d));
    a.lit = a.share * brightest(lamp.power) >= 1e-5;
    return a;
}

// Light scattered towards the ray's origin by the fog lying over its first `distance`
// meters. Lamps: one point per lamp, chosen near the lamp (equiangular sampling), which
// keeps the halos smooth. Sun: one point chosen evenly along the ray.
fn fog_glow(ray: Ray, dir: vec3f, distance: f32, with_lights: bool, rng: ptr<function, Rng>) -> vec3f {
    let length = min(distance, lighting.fog_range);
    if (length <= 0.0) { return vec3f(0.0); }
    let transmitted = exp(-fog_optical_depth(ray.origin, dir, length));
    var glow = (1.0 - transmitted) * (lighting.fog_color * lighting.fog_ambient);
    if (!with_lights) { return glow; }

    let rays = tracing.lamp_rays;
    let choose = rays > 0u && lighting.lamp_count > rays;
    // One random number places the point of every lamp.
    var along_ray = 0.0;
    if (lighting.lamp_count > 0u) { along_ray = random_float(rng); }
    var total = 0.0;
    if (choose) {
        for (var k = 0u; k < lighting.lamp_count; k++) {
            let a = aim_fog(k, ray, dir, length, along_ray);
            if (a.lit) { total += a.share * brightest(lamps[k].power); }
        }
    }
    for (var k = 0u; k < lighting.lamp_count; k++) {
        let a = aim_fog(k, ray, dir, length, along_ray);
        if (!a.lit) { continue; }
        var share = a.share;
        if (choose) {
            let chance = min(1.0, f32(rays) * share * brightest(lamps[k].power) / total);
            if (!(chance > 0.0)) { continue; }
            if (chance < 1.0) {
                if (random_float(rng) >= chance) { continue; }
                share /= chance;
            }
        }
        glow += (share * (lighting.fog_color * lamps[k].power)) * visibility(a.p, a.towards, ray.time, a.d - lamps[k].radius);
    }

    if (brightest(lighting.sun_light) > 0.0) {
        let t = length * random_float(rng);
        let p = ray.origin + t * dir;
        let share = fog_density_at(p.y) * fog_phase(dot(lighting.sun_direction, dir)) * length *
                    exp(-fog_optical_depth(ray.origin, dir, t) - fog_optical_depth(p, lighting.sun_direction, FAR));
        if (share > 1e-6) {
            glow += (share * (lighting.fog_color * lighting.sun_light)) * visibility(p, lighting.sun_direction, ray.time, FAR);
        }
    }
    return glow;
}

// A ray still to trace, and one already traced whose branches are not all back yet.
struct Waiting { ray: Ray, place: Place, weight: vec3f, limit: f32 }
struct Open { light: vec3f, through: f32, glow: vec3f, weight: vec3f, limit: f32, missing: i32 }

// The rays form a tree: the camera ray, the rays that start where it hit, and so on. It
// is walked without any function calling itself: the rays still to trace wait in
// `waiting`, and `open` holds the rays whose branches are not all back yet.
struct Traced { light: vec4f, seen: Seen }

fn trace(first_ray: Ray, rng: ptr<function, Rng>) -> Traced {
    var seen: Seen;
    var waiting: array<Waiting, MAX_DEPTH + 2>;
    var open: array<Open, MAX_DEPTH + 1>;
    var waiting_count = 1;
    var open_count = 0;
    var met = 0.0;
    waiting[0] = Waiting(first_ray, Place(0u, 0u, 1.0), vec3f(1.0), FAR);

    loop {
        waiting_count--;
        let next = waiting[waiting_count];
        let found = trace_clear(next.ray, next.place, open_count == 0, rng);
        if (open_count == 0) {
            seen = found.seen;
            if (found.met) { met = 1.0; }
        }
        var through = 1.0;
        var glow = vec3f(0.0);
        if (lighting.fog_on != 0u) {
            let dir = unit(next.ray.direction);
            through = exp(-fog_optical_depth(next.ray.origin, dir, found.distance));
            glow = fog_glow(next.ray, dir, found.distance, next.place.bounces == 0u, rng);
        }
        open[open_count] = Open(found.surface.light, through, glow, next.weight, next.limit, found.surface.count);
        open_count++;
        // Last branch on top: the first one is traced first, with everything that follows from it.
        for (var i = found.surface.count - 1; i >= 0; i--) {
            let b = found.surface.branches[i];
            waiting[waiting_count] = Waiting(b.ray, b.place, b.weight, b.limit);
            waiting_count++;
        }
        // Rays with nothing left to wait for hand their light to their parent.
        while (open[open_count - 1].missing == 0) {
            open_count--;
            let done = open[open_count];
            let light = done.through * done.light + done.glow;
            if (open_count == 0) { return Traced(vec4f(light, met), seen); }
            open[open_count - 1].light += done.weight * min(light, vec3f(done.limit));
            open[open_count - 1].missing--;
        }
    }
    return Traced(vec4f(0.0), seen);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= view.width || id.y >= view.height) { return; }
    var rng: Rng;
    let ray = camera_ray(id.x, id.y, &rng);
    let traced = trace(ray, &rng);
    let pixel = id.y * view.width + id.x;
    lights[pixel] = traced.light;

    // One more sample of the pixel (as gpu::add_sample); the first one starts the sums.
    var sum = Sums(vec3f(0.0), 0.0, vec3f(0.0), 0.0, vec3f(0.0), 0.0, vec3f(0.0), 0.0);
    if (view.sample != 0u) { sum = sums[pixel]; }
    let c = traced.light.xyz;
    if (abs(c.x + c.y + c.z) <= 3.0e38) {  // otherwise not a number, or endless
        let l = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
        sum.light += c;
        sum.brightness += l;
        sum.brightness2 += l * l;
        if (traced.seen.surface != 0.0) {
            sum.on_surface += 1.0;
            sum.depth += traced.seen.depth;
            sum.albedo += traced.seen.albedo;
            sum.normal += traced.seen.normal;
            sum.position += traced.seen.position;
        }
    }
    sums[pixel] = sum;
}
