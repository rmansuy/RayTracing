#pragma once

// The few WebGPU calls the GPU programs share: opening the graphics processor, turning a
// shader into a compute pipeline, sending tables and reading results back.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

namespace gpu {

inline WGPUStringView view_of(const std::string& text) { return {text.data(), text.size()}; }
inline std::string text_of(WGPUStringView v) { return v.data ? std::string(v.data, v.length) : std::string(); }

// Set when the graphics processor reports an error (the message is printed).
inline bool failed = false;

struct Device {
    WGPUInstance instance = nullptr;
    WGPUAdapter adapter = nullptr;
    WGPUDevice device = nullptr;
    WGPUQueue queue = nullptr;
    std::string name, backend;
    WGPULimits limits = {};
};

// The most powerful graphics processor of the machine; says why on stderr if there is none.
inline std::optional<Device> open_device() {
    Device d;
    d.instance = wgpuCreateInstance(nullptr);
    if (!d.instance) {
        std::fprintf(stderr, "WebGPU could not start\n");
        return std::nullopt;
    }

    WGPURequestAdapterOptions wanted = {};
    wanted.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo adapter_ready = {};
    adapter_ready.mode = WGPUCallbackMode_AllowSpontaneous;
    adapter_ready.callback = [](WGPURequestAdapterStatus status, WGPUAdapter found, WGPUStringView, void* out, void*) {
        if (status == WGPURequestAdapterStatus_Success) *static_cast<WGPUAdapter*>(out) = found;
    };
    adapter_ready.userdata1 = &d.adapter;
    wgpuInstanceRequestAdapter(d.instance, &wanted, adapter_ready);
    for (int i = 0; !d.adapter && i < 1000; ++i) wgpuInstanceProcessEvents(d.instance);
    if (!d.adapter) {
        std::fprintf(stderr, "no graphics processor usable through WebGPU was found\n");
        return std::nullopt;
    }

    WGPUAdapterInfo info = {};
    wgpuAdapterGetInfo(d.adapter, &info);
    d.name = text_of(info.device);
    d.backend = info.backendType == WGPUBackendType_Metal    ? "Metal"
                : info.backendType == WGPUBackendType_Vulkan ? "Vulkan"
                                                             : "another interface";
    wgpuAdapterGetLimits(d.adapter, &d.limits);

    // Big scenes need big tables: everything the graphics processor allows is asked for.
    WGPUDeviceDescriptor device_wanted = {};
    device_wanted.requiredLimits = &d.limits;
    device_wanted.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const*, WGPUErrorType, WGPUStringView message,
                                                            void*, void*) {
        std::fprintf(stderr, "GPU error: %s\n", text_of(message).c_str());
        failed = true;
    };
    WGPURequestDeviceCallbackInfo device_ready = {};
    device_ready.mode = WGPUCallbackMode_AllowSpontaneous;
    device_ready.callback = [](WGPURequestDeviceStatus status, WGPUDevice found, WGPUStringView, void* out, void*) {
        if (status == WGPURequestDeviceStatus_Success) *static_cast<WGPUDevice*>(out) = found;
    };
    device_ready.userdata1 = &d.device;
    wgpuAdapterRequestDevice(d.adapter, &device_wanted, device_ready);
    for (int i = 0; !d.device && i < 1000; ++i) wgpuInstanceProcessEvents(d.instance);
    if (!d.device) {
        std::fprintf(stderr, "the graphics processor refused to open\n");
        return std::nullopt;
    }
    d.queue = wgpuDeviceGetQueue(d.device);
    return d;
}

// Text of the shader files put one after the other; empty if one cannot be read.
inline std::string read_shaders(std::initializer_list<std::string> paths) {
    std::string all;
    for (const std::string& path : paths) {
        std::ifstream in(path);
        if (!in) {
            std::fprintf(stderr, "cannot read the shader %s (run from the folder of the project)\n", path.c_str());
            return {};
        }
        all.append(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        all += '\n';
    }
    return all;
}

// A buffer of the graphics processor, filled with `data` if given.
inline WGPUBuffer make_buffer(const Device& d, WGPUBufferUsage usage, std::uint64_t bytes, const void* data = nullptr) {
    WGPUBufferDescriptor wanted = {};
    wanted.usage = usage | (data ? WGPUBufferUsage_CopyDst : WGPUBufferUsage_None);
    wanted.size = bytes;
    const WGPUBuffer buffer = wgpuDeviceCreateBuffer(d.device, &wanted);
    if (data) wgpuQueueWriteBuffer(d.queue, buffer, 0, data, bytes);
    return buffer;
}

// A table the shaders read. Tables cannot be empty there: an empty one is sent as one
// element of zeros (the shaders are told the sizes that matter).
template <typename T>
WGPUBuffer make_table(const Device& d, const std::vector<T>& rows) {
    if (rows.empty()) {
        const T nothing{};
        return make_buffer(d, WGPUBufferUsage_Storage, sizeof(T), &nothing);
    }
    return make_buffer(d, WGPUBufferUsage_Storage, rows.size() * sizeof(T), rows.data());
}

// A buffer, the binding number the shader knows it by and what the shader does with it.
enum class Use { Constants, Read, Write };  // var<uniform>, var<storage, read>, var<storage, read_write>
struct Bound {
    std::uint32_t binding;
    WGPUBuffer buffer;
    Use use = Use::Read;
};

// A shader ready to run with its buffers.
struct Shader {
    WGPUComputePipeline pipeline = nullptr;
    WGPUBindGroup group = nullptr;

    explicit operator bool() const { return pipeline && group; }
};

// Compute pipeline running the function `main` of the shader on the given buffers (the
// shader need not use them all); empty if the shader has errors.
inline Shader make_shader(const Device& d, const std::string& shader, const std::vector<Bound>& buffers) {
    WGPUShaderSourceWGSL source = {};
    source.chain.sType = WGPUSType_ShaderSourceWGSL;
    source.code = view_of(shader);
    WGPUShaderModuleDescriptor module_wanted = {};
    module_wanted.nextInChain = &source.chain;
    const WGPUShaderModule module = wgpuDeviceCreateShaderModule(d.device, &module_wanted);
    if (failed || !module) return {};

    std::vector<WGPUBindGroupLayoutEntry> slots;
    std::vector<WGPUBindGroupEntry> entries;
    for (const Bound& bound : buffers) {
        WGPUBindGroupLayoutEntry slot = {};
        slot.binding = bound.binding;
        slot.visibility = WGPUShaderStage_Compute;
        slot.buffer.type = bound.use == Use::Constants ? WGPUBufferBindingType_Uniform
                           : bound.use == Use::Read    ? WGPUBufferBindingType_ReadOnlyStorage
                                                       : WGPUBufferBindingType_Storage;
        slots.push_back(slot);
        WGPUBindGroupEntry entry = {};
        entry.binding = bound.binding;
        entry.buffer = bound.buffer;
        entry.size = wgpuBufferGetSize(bound.buffer);
        entries.push_back(entry);
    }
    WGPUBindGroupLayoutDescriptor slots_wanted = {};
    slots_wanted.entryCount = slots.size();
    slots_wanted.entries = slots.data();
    const WGPUBindGroupLayout group_layout = wgpuDeviceCreateBindGroupLayout(d.device, &slots_wanted);
    WGPUPipelineLayoutDescriptor layout_wanted = {};
    layout_wanted.bindGroupLayoutCount = 1;
    layout_wanted.bindGroupLayouts = &group_layout;
    const WGPUPipelineLayout layout = wgpuDeviceCreatePipelineLayout(d.device, &layout_wanted);

    static const std::string entry_point = "main";
    WGPUComputePipelineDescriptor pipeline_wanted = {};
    pipeline_wanted.layout = layout;
    pipeline_wanted.compute.module = module;
    pipeline_wanted.compute.entryPoint = view_of(entry_point);
    Shader program;
    program.pipeline = wgpuDeviceCreateComputePipeline(d.device, &pipeline_wanted);

    WGPUBindGroupDescriptor group_wanted = {};
    group_wanted.layout = group_layout;
    group_wanted.entryCount = entries.size();
    group_wanted.entries = entries.data();
    program.group = wgpuDeviceCreateBindGroup(d.device, &group_wanted);
    return failed ? Shader{} : program;
}

// Runs the program over groups_x * groups_y work groups, then copies `results` into
// `copy` (a buffer made with MapRead | CopyDst) so that it can be read back. Without
// `results`, nothing is copied.
inline void run(const Device& d, const Shader& program, std::uint32_t groups_x, std::uint32_t groups_y,
                WGPUBuffer results = nullptr, WGPUBuffer copy = nullptr) {
    const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(d.device, nullptr);
    const WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
    wgpuComputePassEncoderSetPipeline(pass, program.pipeline);
    wgpuComputePassEncoderSetBindGroup(pass, 0, program.group, 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, groups_x, groups_y, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    if (results) wgpuCommandEncoderCopyBufferToBuffer(encoder, results, 0, copy, 0, wgpuBufferGetSize(results));
    const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(d.queue, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
}

// Copies `results` into `copy`, once the work already asked for is done.
inline void copy_out(const Device& d, WGPUBuffer results, WGPUBuffer copy) {
    const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(d.device, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, results, 0, copy, 0, wgpuBufferGetSize(results));
    const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(d.queue, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
}

// Waits for the work to be done and copies the content of `copy` into `to`.
template <typename T>
bool read_back(const Device& d, WGPUBuffer copy, std::vector<T>& to) {
    const std::uint64_t bytes = wgpuBufferGetSize(copy);
    bool mapped = false;
    WGPUBufferMapCallbackInfo map_ready = {};
    map_ready.mode = WGPUCallbackMode_AllowSpontaneous;
    map_ready.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* out, void*) {
        *static_cast<bool*>(out) = status == WGPUMapAsyncStatus_Success;
    };
    map_ready.userdata1 = &mapped;
    wgpuBufferMapAsync(copy, WGPUMapMode_Read, 0, bytes, map_ready);
    wgpuDevicePoll(d.device, true, nullptr);
    if (failed || !mapped) {
        std::fprintf(stderr, "the results could not be read back\n");
        return false;
    }
    to.resize(bytes / sizeof(T));
    std::memcpy(to.data(), wgpuBufferGetConstMappedRange(copy, 0, bytes), to.size() * sizeof(T));
    wgpuBufferUnmap(copy);
    return true;
}

}  // namespace gpu
