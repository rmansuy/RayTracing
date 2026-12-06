// First step of the renderer on the graphics processor: for a few samples of every pixel
// of a scene, the graphics processor makes the ray of the camera and finds the first
// triangle it meets (gpu/first_hit.wgsl). The same is done here by walking the same
// tables (src/gpu/tables.cpp), and the two are compared. Writes a picture of what the
// graphics processor found: every surface in the plain color of its material, brighter
// when it faces the camera.
//
// Usage: gpu_hits [scene.txt] [output.ppm] [width] [samples]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "core/color.h"
#include "device.h"
#include "gpu/tables.h"
#include "image/ppm.h"
#include "render/camera.h"
#include "render/world.h"
#include "scene/config.h"
#include "scene/scene_loader.h"

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// How much the triangle faces the ray: 1 face-on, 0 edge-on.
double facing(const gpu::Triangle& tri, const gpu::Ray& ray) {
    const Vec3 p0{tri.p0[0], tri.p0[1], tri.p0[2]};
    const Vec3 n = cross(Vec3{tri.p1[0], tri.p1[1], tri.p1[2]} - p0, Vec3{tri.p2[0], tri.p2[1], tri.p2[2]} - p0);
    const Vec3 d{ray.direction[0], ray.direction[1], ray.direction[2]};
    const double lengths = std::sqrt(n.length_squared() * d.length_squared());
    return lengths > 0 ? std::fabs(dot(n, d)) / lengths : 0;
}

int run(int argc, char* argv[]) {
    const char* scene_path = argc > 1 ? argv[1] : "data/scene.txt";
    const char* output = argc > 2 ? argv[2] : "gpu_hits.ppm";

    const Config config = Config::load(scene_path);
    const Section& render_cfg = config.get("render");
    int width = render_cfg.integer("width");
    int height = render_cfg.integer("height");
    if (width < 1 || height < 1) throw ConfigError(render_cfg.where() + " width and height must be positive");
    if (argc > 3) {
        const int w = std::max(16, std::atoi(argv[3]));
        height = std::max(1, static_cast<int>(std::lround(static_cast<double>(height) * w / width)));
        width = w;
    }
    const int samples = std::clamp(argc > 4 ? std::atoi(argv[4]) : 16, 1, 4096);

    std::size_t triangle_count = 0;
    const World world = build_world(config, triangle_count);
    const Camera camera(config.get("camera"), width, height);
    const gpu::Tables tables = gpu::flatten(world.objects);
    gpu::View view = gpu::make_view(camera, width, height, samples, world.settings.epsilon);
    const std::size_t pixels = static_cast<std::size_t>(width) * height;

    const auto device = gpu::open_device();
    if (!device) return 1;
    std::printf("%s: %dx%d, %d samples/pixel, %zu triangles in %zu boxes, on %s through %s\n", scene_path, width,
                height, samples, tables.triangles.size(), tables.nodes.size(), device->name.c_str(),
                device->backend.c_str());

    const std::string shader = gpu::read_shaders({"gpu/rng.wgsl", "gpu/formula.wgsl", "gpu/first_hit.wgsl"});
    if (shader.empty()) return 1;
    const auto compile_start = std::chrono::steady_clock::now();
    const WGPUComputePipeline pipeline = gpu::make_pipeline(*device, shader);
    if (!pipeline) return 1;

    const WGPUBuffer view_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Uniform, sizeof view, &view);
    const std::uint64_t hit_bytes = pixels * sizeof(gpu::FirstHit);
    const WGPUBuffer hits_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, hit_bytes);
    const WGPUBuffer copy = gpu::make_buffer(*device, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, hit_bytes);
    const WGPUBindGroup group =
        gpu::bind(*device, pipeline,
                  {view_buffer, gpu::make_table(*device, tables.nodes), gpu::make_table(*device, tables.triangles),
                   gpu::make_table(*device, tables.parts), hits_buffer, gpu::make_table(*device, tables.code),
                   gpu::make_table(*device, tables.programs), gpu::make_table(*device, tables.regions),
                   gpu::make_table(*device, tables.surfaces), gpu::make_table(*device, tables.surface_regions),
                   gpu::make_table(*device, tables.curves), gpu::make_table(*device, tables.curve_points),
                   gpu::make_table(*device, tables.images), gpu::make_table(*device, tables.pixels)});
    if (gpu::failed || !group) return 1;

    const auto groups_x = static_cast<std::uint32_t>((width + 7) / 8), groups_y = static_cast<std::uint32_t>((height + 7) / 8);
    std::vector<gpu::FirstHit> found;
    // A first run that is not counted: the shader is only made ready when first used.
    gpu::run(*device, pipeline, group, groups_x, groups_y, hits_buffer, copy);
    if (!gpu::read_back(*device, copy, found)) return 1;
    const double compile_seconds = seconds_since(compile_start);

    const std::size_t material_count = world.objects.materials.list.size();
    Image picture(width, height);
    std::size_t same = 0, close = 0, other = 0, met = 0;
    double gpu_seconds = 0, cpu_seconds = 0, worst_gap = 0;
    const unsigned thread_count = std::max(1u, std::thread::hardware_concurrency());
    std::vector<gpu::FirstHit> expected(pixels);

    for (int s = 0; s < samples; ++s) {
        view.sample = static_cast<std::uint32_t>(s);

        const auto gpu_start = std::chrono::steady_clock::now();
        wgpuQueueWriteBuffer(device->queue, view_buffer, 0, &view, sizeof view);
        gpu::run(*device, pipeline, group, groups_x, groups_y, hits_buffer, copy);
        if (!gpu::read_back(*device, copy, found)) return 1;
        gpu_seconds += seconds_since(gpu_start);

        // The same sample here, on every core.
        const auto cpu_start = std::chrono::steady_clock::now();
        std::atomic<int> next_row{0};
        auto worker = [&] {
            for (int j; (j = next_row.fetch_add(1)) < height;)
                for (int i = 0; i < width; ++i)
                    expected[static_cast<std::size_t>(j) * width + i] = gpu::first_hit(
                        tables, gpu::camera_ray(view, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)),
                        view.t_min);
        };
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < thread_count; ++t) threads.emplace_back(worker);
        for (auto& t : threads) t.join();
        cpu_seconds += seconds_since(cpu_start);

        for (std::size_t p = 0; p < pixels; ++p) {
            const gpu::FirstHit& g = found[p];
            const gpu::FirstHit& c = expected[p];
            if (g.triangle == c.triangle && g.material == c.material && g.t == c.t && g.u == c.u && g.v == c.v) {
                ++same;
            } else if (g.triangle == c.triangle && g.material == c.material) {
                ++close;  // same triangle, numbers rounded another way
                worst_gap = std::max(worst_gap, std::fabs(static_cast<double>(g.t) - c.t) / std::max(1e-30, std::fabs(static_cast<double>(c.t))));
            } else {
                ++other;
            }
            if (g.triangle != gpu::kNothing && g.triangle < tables.triangles.size()) {
                ++met;
                const auto i = static_cast<std::uint32_t>(p % static_cast<std::size_t>(width));
                const auto j = static_cast<std::uint32_t>(p / static_cast<std::size_t>(width));
                const double light = 0.1 + 0.9 * facing(tables.triangles[g.triangle], gpu::camera_ray(view, i, j));
                const Color& color = world.objects.materials[static_cast<int>(std::min<std::size_t>(g.material, material_count - 1))].albedo;
                // Lamps and glass have colors of their own range: kept visible.
                picture[p] += light * (0.15 * Color{1, 1, 1} + 0.85 * color / std::max(1.0, brightest(color))) / samples;
            }
        }
    }

    const double rays = static_cast<double>(pixels) * samples;
    std::printf("Shader made ready in %.2f s\n", compile_seconds);
    std::printf("%.0f rays, %.1f %% of them meet something\n", rays, 100.0 * static_cast<double>(met) / rays);
    std::printf("Graphics processor: %.3f s (%.1f million rays/s, results read back included)\n", gpu_seconds,
                rays / gpu_seconds / 1e6);
    std::printf("Processor, %u threads, same tables: %.3f s (%.1f million rays/s)\n", thread_count, cpu_seconds,
                rays / cpu_seconds / 1e6);
    std::printf("Same triangle and material, same numbers to the last digit: %zu (%.3f %%)\n", same, 100.0 * static_cast<double>(same) / rays);
    std::printf("Same triangle and material, numbers rounded another way: %zu (largest gap in distance: %.1e of it)\n", close, worst_gap);
    std::printf("Another triangle or material: %zu (%.4f %%)\n", other, 100.0 * static_cast<double>(other) / rays);

    if (!write_ppm(output, picture)) {
        std::fprintf(stderr, "cannot open %s for writing\n", output);
        return 1;
    }
    std::printf("Picture of what the graphics processor found: %s\n", output);
    // Rays that graze an edge may fall on either side; more than that would be a fault.
    return static_cast<double>(other) <= rays / 1000 ? 0 : 1;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const ConfigError& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
