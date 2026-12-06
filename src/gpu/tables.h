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
    std::uint32_t regions;  // kNothing, or the surface with regions it belongs to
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

struct Tables {
    std::vector<Node> nodes;
    std::vector<Triangle> triangles;
    std::vector<Part> parts;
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
};

// The shaders read these tables byte for byte.
static_assert(sizeof(Node) == 32 && sizeof(Triangle) == 48 && sizeof(Part) == 64 && sizeof(View) == 112 &&
              sizeof(FirstHit) == 16);

Tables flatten(const Scene& scene);
View make_view(const Camera& camera, int width, int height, int samples, double t_min);

// The ray of a sample of a pixel: the same one the renderer traces (same random
// numbers), in single precision.
Ray camera_ray(const View& view, std::uint32_t i, std::uint32_t j);

// First triangle met by the ray, walking the tables exactly as the shader does.
// Regions are not looked at yet: holes are not cut.
FirstHit first_hit(const Tables& tables, const Ray& ray, float t_min);

}  // namespace gpu
