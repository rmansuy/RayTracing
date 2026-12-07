#pragma once

// Sends the tables of a scene (src/gpu/tables.h) to the graphics processor, each one
// under the binding number gpu/scene.wgsl knows it by.

#include <string>
#include <vector>

#include "device.h"
#include "gpu/tables.h"

namespace gpu {

inline constexpr std::uint32_t kViewBinding = 0, kHitsBinding = 4, kLampsBinding = 17, kLightsBinding = 18,
                               kTracingBinding = 19, kSumsBinding = 20;

// The constants gpu/scene.wgsl needs: the walks of the trees keep at most one node
// waiting per level, so their stacks are made just large enough (a smaller stack leaves
// more room on the graphics processor for other pixels). A size that is a power of two
// was measured 20 % slower on Metal (night scene, Apple M5): one more place avoids it.
inline std::string scene_constants(const Tables& t) {
    std::uint32_t size = tree_depth(t) + 1;
    if ((size & (size - 1)) == 0) ++size;
    return "const STACK_SIZE = " + std::to_string(size) + ";\n";
}

// The tables gpu/scene.wgsl reads; `view_buffer` is the one that changes at each sample.
inline std::vector<Bound> scene_buffers(const Device& d, const Tables& t, WGPUBuffer view_buffer) {
    return {{kViewBinding, view_buffer, Use::Constants},
            {1, make_table(d, t.nodes)},
            {2, make_table(d, t.triangles)},
            {3, make_table(d, t.parts)},
            {5, make_table(d, t.code)},
            {6, make_table(d, t.programs)},
            {7, make_table(d, t.regions)},
            {8, make_table(d, t.surfaces)},
            {9, make_table(d, t.surface_regions)},
            {10, make_table(d, t.curves)},
            {11, make_table(d, t.curve_points)},
            {12, make_table(d, t.images)},
            {13, make_table(d, t.pixels)},
            {14, make_table(d, t.corners)},
            {15, make_table(d, t.materials)},
            {16, make_buffer(d, WGPUBufferUsage_Uniform, sizeof t.lighting, &t.lighting), Use::Constants}};
}

}  // namespace gpu
