// First contact with the graphics processor through WebGPU: shows which one was found,
// then has it compute random numbers with the generator of the renderer (PCG32) and
// checks them against the ones computed here. The shading language has no 64-bit
// integers: the generator's state is kept there as two 32-bit halves.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#include "core/sampling.h"

namespace {

const char* kShader = R"(
// A 64-bit number as two halves.
struct U64 { hi: u32, lo: u32 }

// Full 64-bit product of two 32-bit numbers.
fn mul32(a: u32, b: u32) -> U64 {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return U64(p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u), (p00 & 0xffffu) | (mid << 16u));
}

fn add64(a: U64, b: U64) -> U64 {
    let lo = a.lo + b.lo;
    return U64(a.hi + b.hi + u32(lo < a.lo), lo);
}

// Low 64 bits of a * 6364136223846793005.
fn times_multiplier(a: U64) -> U64 {
    let mh = 0x5851f42du; let ml = 0x4c957f2du;
    let low = mul32(a.lo, ml);
    return U64(low.hi + a.hi * ml + a.lo * mh, low.lo);
}

struct Rng { state: U64, step: U64 }

fn rng_next(rng: ptr<function, Rng>) -> u32 {
    let old = (*rng).state;
    (*rng).state = add64(times_multiplier(old), (*rng).step);
    // ((old >> 18) ^ old) >> 27, kept on 32 bits, then turned by the top 5 bits of old.
    let x = U64(old.hi ^ (old.hi >> 18u), old.lo ^ ((old.lo >> 18u) | (old.hi << 14u)));
    let mixed = (x.lo >> 27u) | (x.hi << 5u);
    let turn = old.hi >> 27u;
    return (mixed >> turn) | (mixed << ((32u - turn) & 31u));
}

fn rng_start(seed: u32, stream: u32) -> Rng {
    var rng = Rng(U64(0u, 0u), U64(stream >> 31u, (stream << 1u) | 1u));
    rng_next(&rng);
    rng.state = add64(rng.state, U64(0u, seed));
    rng_next(&rng);
    return rng;
}

@group(0) @binding(0) var<storage, read_write> numbers: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // One sample for each call: four numbers in a row from its own generator.
    let sample = id.x;
    if (sample * 4u + 3u >= arrayLength(&numbers)) { return; }
    var rng = rng_start(sample % 16u, sample / 16u);
    for (var k = 0u; k < 4u; k++) { numbers[sample * 4u + k] = rng_next(&rng); }
}
)";

WGPUStringView view(const char* text) { return {text, std::strlen(text)}; }
std::string text_of(WGPUStringView v) { return v.data ? std::string(v.data, v.length) : std::string(); }

bool failed = false;

void on_error(WGPUDevice const*, WGPUErrorType, WGPUStringView message, void*, void*) {
    std::fprintf(stderr, "GPU error: %s\n", text_of(message).c_str());
    failed = true;
}

}  // namespace

int main() {
    const WGPUInstance instance = wgpuCreateInstance(nullptr);
    if (!instance) {
        std::fprintf(stderr, "WebGPU could not start\n");
        return 1;
    }

    WGPUAdapter adapter = nullptr;
    WGPURequestAdapterOptions wanted = {};
    wanted.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo adapter_ready = {};
    adapter_ready.mode = WGPUCallbackMode_AllowSpontaneous;
    adapter_ready.callback = [](WGPURequestAdapterStatus status, WGPUAdapter found, WGPUStringView, void* out, void*) {
        if (status == WGPURequestAdapterStatus_Success) *static_cast<WGPUAdapter*>(out) = found;
    };
    adapter_ready.userdata1 = &adapter;
    wgpuInstanceRequestAdapter(instance, &wanted, adapter_ready);
    for (int i = 0; !adapter && i < 1000; ++i) wgpuInstanceProcessEvents(instance);
    if (!adapter) {
        std::fprintf(stderr, "no graphics processor usable through WebGPU was found\n");
        return 1;
    }

    WGPUAdapterInfo info = {};
    wgpuAdapterGetInfo(adapter, &info);
    const char* backend = info.backendType == WGPUBackendType_Metal    ? "Metal"
                          : info.backendType == WGPUBackendType_Vulkan ? "Vulkan"
                                                                       : "other";
    std::printf("Graphics processor: %s (%s), through %s\n", text_of(info.device).c_str(),
                text_of(info.description).c_str(), backend);
    WGPULimits limits = {};
    wgpuAdapterGetLimits(adapter, &limits);
    std::printf("Largest buffer: %llu MB; largest buffer a shader can read: %llu MB; buffers per shader: %u\n",
                static_cast<unsigned long long>(limits.maxBufferSize >> 20),
                static_cast<unsigned long long>(limits.maxStorageBufferBindingSize >> 20),
                limits.maxStorageBuffersPerShaderStage);

    WGPUDevice device = nullptr;
    WGPUDeviceDescriptor device_wanted = {};
    device_wanted.uncapturedErrorCallbackInfo.callback = on_error;
    WGPURequestDeviceCallbackInfo device_ready = {};
    device_ready.mode = WGPUCallbackMode_AllowSpontaneous;
    device_ready.callback = [](WGPURequestDeviceStatus status, WGPUDevice found, WGPUStringView, void* out, void*) {
        if (status == WGPURequestDeviceStatus_Success) *static_cast<WGPUDevice*>(out) = found;
    };
    device_ready.userdata1 = &device;
    wgpuAdapterRequestDevice(adapter, &device_wanted, device_ready);
    for (int i = 0; !device && i < 1000; ++i) wgpuInstanceProcessEvents(instance);
    if (!device) {
        std::fprintf(stderr, "the graphics processor refused to open\n");
        return 1;
    }
    const WGPUQueue queue = wgpuDeviceGetQueue(device);

    WGPUShaderSourceWGSL source = {};
    source.chain.sType = WGPUSType_ShaderSourceWGSL;
    source.code = view(kShader);
    WGPUShaderModuleDescriptor module_wanted = {};
    module_wanted.nextInChain = &source.chain;
    const WGPUShaderModule module = wgpuDeviceCreateShaderModule(device, &module_wanted);

    WGPUComputePipelineDescriptor pipeline_wanted = {};
    pipeline_wanted.compute.module = module;
    pipeline_wanted.compute.entryPoint = view("main");
    const WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(device, &pipeline_wanted);
    if (failed || !pipeline) return 1;

    const std::uint32_t count = 1u << 20;  // numbers to compute
    const std::uint64_t bytes = std::uint64_t{count} * sizeof(std::uint32_t);
    WGPUBufferDescriptor numbers_wanted = {};
    numbers_wanted.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc;
    numbers_wanted.size = bytes;
    const WGPUBuffer numbers = wgpuDeviceCreateBuffer(device, &numbers_wanted);
    WGPUBufferDescriptor copy_wanted = {};
    copy_wanted.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    copy_wanted.size = bytes;
    const WGPUBuffer copy = wgpuDeviceCreateBuffer(device, &copy_wanted);

    WGPUBindGroupEntry entry = {};
    entry.binding = 0;
    entry.buffer = numbers;
    entry.size = bytes;
    WGPUBindGroupDescriptor group_wanted = {};
    group_wanted.layout = wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
    group_wanted.entryCount = 1;
    group_wanted.entries = &entry;
    const WGPUBindGroup group = wgpuDeviceCreateBindGroup(device, &group_wanted);

    const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device, nullptr);
    const WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
    wgpuComputePassEncoderSetPipeline(pass, pipeline);
    wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, count / 4 / 64, 1, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, numbers, 0, copy, 0, bytes);
    const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(queue, 1, &commands);

    bool mapped = false;
    WGPUBufferMapCallbackInfo map_ready = {};
    map_ready.mode = WGPUCallbackMode_AllowSpontaneous;
    map_ready.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* out, void*) {
        *static_cast<bool*>(out) = status == WGPUMapAsyncStatus_Success;
    };
    map_ready.userdata1 = &mapped;
    wgpuBufferMapAsync(copy, WGPUMapMode_Read, 0, bytes, map_ready);
    wgpuDevicePoll(device, true, nullptr);
    if (failed || !mapped) {
        std::fprintf(stderr, "the results could not be read back\n");
        return 1;
    }
    const auto* found = static_cast<const std::uint32_t*>(wgpuBufferGetConstMappedRange(copy, 0, bytes));

    // The same numbers computed here.
    std::uint32_t wrong = 0;
    for (std::uint32_t sample = 0; sample < count / 4; ++sample) {
        Rng rng(sample % 16, sample / 16);
        for (int k = 0; k < 4; ++k)
            if (found[sample * 4 + k] != rng()) ++wrong;
    }
    wgpuBufferUnmap(copy);
    std::printf("%u random numbers computed on the graphics processor, %u differ from the processor's\n", count, wrong);
    return wrong == 0 ? 0 : 1;
}
