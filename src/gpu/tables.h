#pragma once

// The scene as the graphics processor receives it: tables of plain numbers, in single
// precision, laid out exactly as the shaders read them. Nothing here needs a graphics
// processor: the same tables can be walked on the processor (first_hit), which is how
// the shaders are checked.

#include <cstdint>
#include <vector>

#include "geometry/objects.h"
#include "core/sampling.h"
#include "render/camera.h"
#include "render/world.h"

namespace gpu {

inline constexpr std::uint32_t kLeaf = 0x80000000u;
inline constexpr std::uint32_t kNothing = 0xffffffffu;
inline constexpr float kFar = 3.0e38f;  // further than anything (the shaders have no infinity)
inline constexpr int kStackSize = 96;   // as the meshes: their trees are never deeper

// A box of the tree. Inner node: `a` and `b` are its two children. Leaf (`b` has the
// kLeaf bit): `a` is its first triangle, the rest of `b` how many it holds.
struct Node {
    float lo[3];
    std::uint32_t a;
    float hi[3];
    std::uint32_t b;
};

// A triangle; they are stored in the order of the leaves of the tree.
struct Triangle {
    float p0[3];
    std::uint32_t id;  // its number in the scene, counted part after part
    float p1[3];
    std::uint32_t material;
    float p2[3];
    std::uint32_t surface;  // kNothing, or the surface with regions it belongs to
};

// What the triangle of the same number looks like at its three corners.
struct Corners {
    float n0[3];
    std::uint32_t smooth;  // 0: flat, the normals of the corners are not used
    float n1[3];
    std::uint32_t unused = 0;
    float n2[3];
    std::uint32_t unused2 = 0;
};

// A material (see Material). Formulas and pictures are named by their number in the
// tables, kNothing where the material has none.
struct Material {
    float albedo[3];
    std::uint32_t type;  // Material::Type
    std::uint32_t bump;  // formula of the relief
    float bump_step;
    std::uint32_t texture;   // formula that multiplies the color
    std::uint32_t photo;     // picture laid on the object...
    std::uint32_t photo_at;  // ...and the formula that says where to read it
    float specular, specular_power;
    float flakes;
    float flake_color[3];
    float flake_size;
    float flake_spread, flake_power;
    float shine, fresnel;
    float roughness, ior;
    float unused[2] = {0, 0};
};

// A lamp (see Lamp).
struct Lamp {
    float position[3];
    float radius;
    float power[3];
    std::uint32_t spot;
    float direction[3];
    float cos_inner;
    float shift[3];
    float cos_outer;
    std::uint32_t cut;
    float cut_low, cut_high;
    float unused = 0;
};

// The sun, the fog and the sizes of the tables that may be empty (see Sun, Fog).
struct Lighting {
    float sun_direction[3];
    float sun_radius;
    float sun_u[3];
    std::uint32_t part_count;
    float sun_v[3];
    std::uint32_t lamp_count;
    float sun_light[3];
    std::uint32_t fog_on;
    float fog_color[3];
    float fog_density;
    float fog_ambient[3];
    float fog_height;
    float fog_base, fog_anisotropy, fog_range;
    float epsilon;  // keeps a ray from hitting again the surface it starts on
};

// Objects that stand still or move together (see Part and Motion).
struct Part {
    std::uint32_t root;  // first node of its tree
    std::uint32_t moving;
    std::uint32_t shadow;
    std::uint32_t unused = 0;
    float shift[3];
    float angle;
    float axis[3];
    float unused2 = 0;
    float center[3];
    float unused3 = 0;
};

// An instruction of a formula (see expr::Instr). `arg` is a slot, a builtin, a curve or a
// picture, by its number; for a constant, the bits of its value.
struct Instr {
    std::uint32_t op;
    std::uint32_t arg;
};

// A formula: `count` instructions from `first` on. Its results are left in the slots
// from `results` on.
struct Program {
    std::uint32_t first, count, results, slots;
};

// Where its formula holds, the surface gets this material (kNothing: a hole).
struct Region {
    std::uint32_t program, material;
};

// A surface with regions: `count` numbers of regions from `first` on in the table
// `surface_regions`, the first one that holds wins; `fallback` where none does. The
// formulas see the point as it was before the object was put in its place (see Transform).
struct Surface {
    float offset[3];
    float cos_yaw;
    float sin_yaw;
    std::uint32_t mirrored;
    std::uint32_t first, count;
    std::uint32_t fallback;
    std::uint32_t opaque;  // 1 if no region is a hole or lets the light through: shadows need no formula
    std::uint32_t unused[2] = {0, 0};
};

// A curve: `count` points (position, value) from `first` on in the table of points.
struct CurveRange {
    std::uint32_t first, count;
};

// A picture: its width * height pixels, three numbers each, from `first` on in `pixels`.
struct ImageRange {
    std::uint32_t first, width, height, unused = 0;
};

struct Point2 {
    float x, y;
};

// The sky and the limits of the tracing (see Sky, Sun, TraceSettings).
struct Tracing {
    float fill[3];  // light assumed to come from everywhere once the bounces are used up
    std::uint32_t max_depth;
    float sun_color[3];  // the sun as seen in the sky and in the reflections
    float sun_glow;
    float sun_size;
    float min_contribution;
    float bounce_limit;
    std::uint32_t bounces;
    std::uint32_t sky_program;  // formula of the color of the sky, or kNothing: a photo...
    std::uint32_t sky_first, sky_width, sky_height;  // ...in the table of pixels
    float sky_rotation, sky_strength, sky_limit;
    std::uint32_t lamp_rays;  // shadow rays sent to the lamps from a point, on average (0: one to every lamp)
};

struct Tables {
    std::vector<Node> nodes;
    std::vector<Triangle> triangles;
    std::vector<Part> parts;
    std::vector<Corners> corners;  // one for each triangle
    std::vector<Material> materials;
    std::vector<Lamp> lamps;
    Lighting lighting{};
    Tracing tracing{};
    // Formulas and what they read.
    std::vector<Instr> code;
    std::vector<Program> programs;
    std::vector<Region> regions;
    std::vector<Surface> surfaces;
    std::vector<std::uint32_t> surface_regions;
    std::vector<CurveRange> curves;
    std::vector<Point2> curve_points;
    std::vector<ImageRange> images;
    std::vector<float> pixels;
};

// The camera and which sample of the pixels is wanted.
struct View {
    float look_from[3];
    float lens_radius;
    float pixel00[3];
    std::uint32_t width;
    float pixel_du[3];
    std::uint32_t height;
    float pixel_dv[3];
    std::uint32_t samples;  // samples per pixel of the whole picture
    float lens_u[3];
    std::uint32_t grid;     // the first grid * grid samples are spread on a grid in the pixel
    float lens_v[3];
    std::uint32_t sample;   // the sample to compute
    float t_min;            // rays start this far from their origin
    float unused[3] = {0, 0, 0};
};

struct Ray {
    float origin[3];
    float direction[3];
    float time;
};

// What a ray meets first.
struct FirstHit {
    float t;                 // distance, in lengths of the ray's direction
    std::uint32_t triangle;  // its place in the table of triangles, or kNothing
    float u, v;              // where in the triangle
    std::uint32_t material;  // the one of the triangle, or of the region the point is in
    std::uint32_t part;      // the part the triangle belongs to
};

// The surface where a ray lands (see Hit).
struct SurfaceHit {
    float t;
    std::uint32_t triangle;  // kNothing: the ray meets nothing, the rest means nothing
    std::uint32_t material;
    std::uint32_t front;     // 1 if the ray hit the outside of the surface
    float point[3];
    float unused = 0;
    float normal[3];         // unit, facing against the ray, tilted by the relief of the material
    float unused2 = 0;
    float local[3];          // the same point on the object at rest
    float unused3 = 0;
};

// Light found along a ray.
struct Light {
    float color[3];
    float met;  // 1 if the ray landed on a surface
};

// What a camera ray first meets (see Guide): guides the removal of the grain.
struct Seen {
    float albedo[3];
    float surface;  // 1 on a surface; 0 on the sky or a light, which are left untouched
    float normal[3];
    float depth;
    float position[3];
    float unused;
};

// What the samples of a pixel add up to: the picture, and what guides the removal of
// its grain (as the sums of render_image).
struct Sums {
    float light[3];
    float brightness;   // sum of the luminances...
    float albedo[3];
    float brightness2;  // ...and of their squares: how noisy the pixel is
    float normal[3];
    float on_surface;   // samples that met a surface; the sums of what they saw are around
    float position[3];
    float depth;
};
static_assert(sizeof(Seen) == 48 && sizeof(Sums) == 64);

// The shaders read these tables byte for byte.
static_assert(sizeof(Node) == 32 && sizeof(Triangle) == 48 && sizeof(Part) == 64 && sizeof(View) == 112 &&
              sizeof(FirstHit) == 24 && sizeof(SurfaceHit) == 64 && sizeof(Light) == 16 && sizeof(Lamp) == 80 &&
              sizeof(Lighting) == 112 && sizeof(Tracing) == 80 && sizeof(Corners) == 48 &&
              sizeof(Material) == 96 && sizeof(Instr) == 8 && sizeof(Program) == 16 && sizeof(Region) == 8 &&
              sizeof(Surface) == 48 && sizeof(CurveRange) == 8 && sizeof(ImageRange) == 16 && sizeof(Point2) == 8);

// The objects alone (no lamps, no sun), then with all that lights them.
Tables flatten(const Scene& scene);
Tables flatten(const World& world);
View make_view(const Camera& camera, int width, int height, int samples, double t_min);

// The ray of a sample of a pixel: the same one the renderer traces (same random
// numbers), in single precision.
Ray camera_ray(const View& view, std::uint32_t i, std::uint32_t j);
// The same, leaving in `rng` the random numbers that follow, for what the ray finds.
Ray camera_ray(const View& view, std::uint32_t i, std::uint32_t j, Rng& rng);

// Runs a formula on its table of values (at least expr::kMaxSlots of them, the first ones
// holding the parameters), in single precision, exactly as the interpreting shader does.
void run_program(const Tables& tables, std::uint32_t program, float* slots);

// Material of a surface with regions at the point p, or kNothing for a hole.
std::uint32_t material_at(const Tables& tables, std::uint32_t surface, const float* p);

// First triangle met by the ray, walking the tables exactly as the shader does. The
// holes cut by the regions let the ray through.
FirstHit first_hit(const Tables& tables, const Ray& ray, float t_min);

// The same with what the surface is like there: where the ray lands, the normal (smoothed
// between the corners of the triangle, tilted by the relief), the side that was hit.
SurfaceHit surface_hit(const Tables& tables, const Ray& ray, float t_min);

// Share of the light (per color) that gets through along the ray between t_min and
// t_max: nothing behind something opaque, tinted by the glass that is crossed.
void transmittance(const Tables& tables, const Ray& ray, float t_min, float t_max, float* through);

// The three values a formula gives at the point p (0 for those it does not give).
void formula_at(const Tables& tables, std::uint32_t program, const float* p, float* values);

// Color of the endlessly repeated picture at (u, v) (as Picture::at).
void picture_color(const Tables& tables, std::uint32_t image, float u, float v, float* rgb);

// The scrambled number of a small cube of space (expr::lattice_hash).
std::uint32_t lattice(std::int32_t x, std::int32_t y, std::int32_t z);

// Number of levels of the deepest tree: the walks of the trees never keep more nodes
// waiting than that.
std::uint32_t tree_depth(const Tables& tables);

}  // namespace gpu
