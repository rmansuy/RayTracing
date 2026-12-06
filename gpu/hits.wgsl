// For one sample of every pixel: the surface the ray of the camera lands on.

@group(0) @binding(4) var<storage, read_write> hits: array<SurfaceHit>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= view.width || id.y >= view.height) { return; }
    var rng: Rng;
    var scratch: Scratch;
    let ray = camera_ray(id.x, id.y, &rng);
    hits[id.y * view.width + id.x] = surface_hit(ray, view.t_min, &scratch);
}
