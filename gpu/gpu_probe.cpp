// First contact with the graphics processor through WebGPU: shows which one was found,
// then has it compute random numbers with the generator of the renderer (PCG32,
// gpu/rng.wgsl) and checks them against the ones computed here.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "core/sampling.h"
#include "device.h"

namespace {

const char* kMain = R"(
@group(0) @binding(0) var<storage, read_write> numbers: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // One sample for each call: four numbers in a row from its own generator.
    let sample_index = id.x;
    if (sample_index * 4u + 3u >= arrayLength(&numbers)) { return; }
    var rng = rng_start(sample_index % 16u, sample_index / 16u);
    for (var k = 0u; k < 4u; k++) { numbers[sample_index * 4u + k] = rng_next(&rng); }
}
)";

}  // namespace

int main() {
    const auto device = gpu::open_device();
    if (!device) return 1;
    std::printf("Graphics processor: %s, through %s\n", device->name.c_str(), device->backend.c_str());
    std::printf("Largest buffer: %llu MB; largest buffer a shader can read: %llu MB; buffers per shader: %u\n",
                static_cast<unsigned long long>(device->limits.maxBufferSize >> 20),
                static_cast<unsigned long long>(device->limits.maxStorageBufferBindingSize >> 20),
                device->limits.maxStorageBuffersPerShaderStage);

    const std::string rng_shader = gpu::read_shaders({"gpu/rng.wgsl"});
    if (rng_shader.empty()) return 1;
    const WGPUComputePipeline pipeline = gpu::make_pipeline(*device, rng_shader + kMain);
    if (!pipeline) return 1;

    const std::uint32_t count = 1u << 20;  // numbers to compute
    const std::uint64_t bytes = std::uint64_t{count} * sizeof(std::uint32_t);
    const WGPUBuffer numbers = gpu::make_buffer(*device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, bytes);
    const WGPUBuffer copy = gpu::make_buffer(*device, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, bytes);
    gpu::run(*device, pipeline, gpu::bind(*device, pipeline, {{0, numbers}}), count / 4 / 64, 1, numbers, copy);
    std::vector<std::uint32_t> found;
    if (!gpu::read_back(*device, copy, found)) return 1;

    // The same numbers computed here.
    std::uint32_t wrong = 0;
    for (std::uint32_t sample = 0; sample < count / 4; ++sample) {
        Rng rng(sample % 16, sample / 16);
        for (int k = 0; k < 4; ++k)
            if (found[sample * 4 + k] != rng()) ++wrong;
    }
    std::printf("%u random numbers computed on the graphics processor, %u differ from the processor's\n", count, wrong);
    return wrong == 0 ? 0 : 1;
}
