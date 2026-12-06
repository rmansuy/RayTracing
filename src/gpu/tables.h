#pragma once

// The scene as the graphics processor receives it: tables of plain numbers, in single
// precision, laid out exactly as the shaders read them. Nothing here needs a graphics
// processor: the same tables can be walked on the processor (first_hit), which is how
// the shaders are checked.

#include <cstdint>
#include <vector>

#include "geometry/objects.h"
#include "render/camera.h"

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
    std::uint32_t unused[3] = {0, 0, 0};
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

struct Tables {
    std::vector<Node> nodes;
    std::vector<Triangle> triangles;
    std::vector<Part> parts;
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
};

// The shaders read these tables byte for byte.
static_assert(sizeof(Node) == 32 && sizeof(Triangle) == 48 && sizeof(Part) == 64 && sizeof(View) == 112 &&
              sizeof(FirstHit) == 20 && sizeof(Instr) == 8 && sizeof(Program) == 16 && sizeof(Region) == 8 &&
              sizeof(Surface) == 48 && sizeof(CurveRange) == 8 && sizeof(ImageRange) == 16 && sizeof(Point2) == 8);

Tables flatten(const Scene& scene);
View make_view(const Camera& camera, int width, int height, int samples, double t_min);

// The ray of a sample of a pixel: the same one the renderer traces (same random
// numbers), in single precision.
Ray camera_ray(const View& view, std::uint32_t i, std::uint32_t j);

// Runs a formula on its table of values (at least expr::kMaxSlots of them, the first ones
// holding the parameters), in single precision, exactly as the shader does.
void run_program(const Tables& tables, std::uint32_t program, float* slots);

// Material of a surface with regions at the point p, or kNothing for a hole.
std::uint32_t material_at(const Tables& tables, std::uint32_t surface, const float* p);

// First triangle met by the ray, walking the tables exactly as the shader does. The
// holes cut by the regions let the ray through.
FirstHit first_hit(const Tables& tables, const Ray& ray, float t_min);

}  // namespace gpu
