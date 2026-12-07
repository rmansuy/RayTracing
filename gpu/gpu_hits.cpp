// First step of the renderer on the graphics processor: for a few samples of every pixel
// of a scene, the graphics processor makes the ray of the camera, finds the first
// triangle it meets and what the surface is like there (gpu/scene.wgsl). The same is done here by walking the same
// tables (src/gpu/tables.cpp), and the two are compared. Writes a picture of what the
// graphics processor found: every surface in the plain color of its material, brighter
// where its normal faces the camera.
//
// Usage: gpu_hits [scene.txt] [output.ppm] [width] [samples]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "core/color.h"
#include "device.h"
#include "scene_buffers.h"
#include "gpu/formula_wgsl.h"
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

Vec3 normal_of(const gpu::SurfaceHit& hit) { return {hit.normal[0], hit.normal[1], hit.normal[2]}; }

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
    const gpu::Tables tables = gpu::flatten(world);
    gpu::View view = gpu::make_view(camera, width, height, samples, world.settings.epsilon);
    const std::size_t pixels = static_cast<std::size_t>(width) * height;

    const auto device = gpu::open_device();
    if (!device) return 1;
    std::printf("%s: %dx%d, %d samples/pixel, %zu triangles in %zu boxes, on %s through %s\n", scene_path, width,
                height, samples, tables.triangles.size(), tables.nodes.size(), device->name.c_str(),
                device->backend.c_str());

    // The formulas of the scene are translated into the shading language, unless asked
    // to run them one instruction at a time (slow; to check the translation).
    const bool interpret = std::getenv("GPU_INTERPRET") != nullptr;
    const std::string before = gpu::read_shaders({"gpu/rng.wgsl", "gpu/formula.wgsl"});
    const std::string formulas = interpret ? gpu::read_shaders({"gpu/formula_interpreter.wgsl"}) : gpu::formulas_to_wgsl(tables);
    const std::string after = gpu::read_shaders({"gpu/scene.wgsl", "gpu/hits.wgsl"});
    if (before.empty() || formulas.empty() || after.empty()) return 1;
    const std::string shader = gpu::scene_constants(tables) + before + formulas + after;
    std::printf("Formulas: %zu, %s\n", tables.programs.size(), interpret ? "run one instruction at a time" : "translated into the shading language");
    const WGPUBuffer view_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Uniform, sizeof view, &view);
    const std::uint64_t hit_bytes = pixels * sizeof(gpu::SurfaceHit);
    const WGPUBuffer hits_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, hit_bytes);
    const WGPUBuffer copy = gpu::make_buffer(*device, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, hit_bytes);
    std::vector<gpu::Bound> buffers = gpu::scene_buffers(*device, tables, view_buffer);
    buffers.push_back({gpu::kHitsBinding, hits_buffer, gpu::Use::Write});
    const auto compile_start = std::chrono::steady_clock::now();
    const gpu::Shader program = gpu::make_shader(*device, shader, buffers);
    if (!program) return 1;

    const auto groups_x = static_cast<std::uint32_t>((width + 7) / 8), groups_y = static_cast<std::uint32_t>((height + 7) / 8);
    std::vector<gpu::SurfaceHit> found;
    // A first run that is not counted: the shader is only made ready when first used.
    gpu::run(*device, program, groups_x, groups_y, hits_buffer, copy);
    if (!gpu::read_back(*device, copy, found)) return 1;
    const double compile_seconds = seconds_since(compile_start);

    const std::size_t material_count = world.objects.materials.list.size();
    Image picture(width, height);
    std::size_t same = 0, close = 0, other = 0, met = 0, tilted = 0, very_tilted = 0;
    std::size_t engine_hits = 0, engine_other = 0, engine_tilted = 0, engine_very_tilted = 0;
    double gpu_seconds = 0, cpu_seconds = 0, worst_gap = 0;
    const unsigned thread_count = std::max(1u, std::thread::hardware_concurrency());
    std::vector<gpu::SurfaceHit> expected(pixels);

    for (int s = 0; s < samples; ++s) {
        view.sample = static_cast<std::uint32_t>(s);

        const auto gpu_start = std::chrono::steady_clock::now();
        wgpuQueueWriteBuffer(device->queue, view_buffer, 0, &view, sizeof view);
        gpu::run(*device, program, groups_x, groups_y, hits_buffer, copy);
        if (!gpu::read_back(*device, copy, found)) return 1;
        gpu_seconds += seconds_since(gpu_start);

        // The same sample here, on every core.
        const auto cpu_start = std::chrono::steady_clock::now();
        std::atomic<int> next_row{0};
        auto worker = [&] {
            for (int j; (j = next_row.fetch_add(1)) < height;)
                for (int i = 0; i < width; ++i)
                    expected[static_cast<std::size_t>(j) * width + i] = gpu::surface_hit(
                        tables, gpu::camera_ray(view, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)),
                        view.t_min);
        };
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < thread_count; ++t) threads.emplace_back(worker);
        for (auto& t : threads) t.join();
        cpu_seconds += seconds_since(cpu_start);

        // Once, the engine itself (double precision) on the same rays: what single
        // precision costs.
        if (s == 0) {
            std::atomic<int> row{0};
            std::atomic<std::size_t> hit_count{0}, missed{0}, a_bit{0}, a_lot{0};
            auto engine_worker = [&] {
                for (int j; (j = row.fetch_add(1)) < height;)
                    for (int i = 0; i < width; ++i) {
                        const gpu::Ray flat = gpu::camera_ray(view, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j));
                        const Ray ray{{flat.origin[0], flat.origin[1], flat.origin[2]},
                                      {flat.direction[0], flat.direction[1], flat.direction[2]},
                                      flat.time};
                        const auto hit = closest_hit(world, ray);
                        const gpu::SurfaceHit& c = expected[static_cast<std::size_t>(j) * width + i];
                        if (hit) ++hit_count;
                        if (hit.has_value() != (c.triangle != gpu::kNothing) ||
                            (hit && (static_cast<std::uint32_t>(hit->material) != c.material || hit->front_face != (c.front != 0)))) {
                            ++missed;
                        } else if (hit) {
                            const double turn = (hit->normal - normal_of(c)).length();
                            if (turn > 0.01) ++a_bit;
                            if (turn > 0.1) ++a_lot;
                        }
                    }
            };
            std::vector<std::thread> engine_threads;
            for (unsigned t = 0; t < thread_count; ++t) engine_threads.emplace_back(engine_worker);
            for (auto& t : engine_threads) t.join();
            engine_hits = hit_count;
            engine_other = missed;
            engine_tilted = a_bit;
            engine_very_tilted = a_lot;
        }

        for (std::size_t p = 0; p < pixels; ++p) {
            const gpu::SurfaceHit& g = found[p];
            const gpu::SurfaceHit& c = expected[p];
            if (g.triangle != c.triangle || g.material != c.material || g.front != c.front) {
                ++other;
            } else if (g.t == c.t && std::memcmp(g.point, c.point, sizeof g.point) == 0 &&
                       std::memcmp(g.normal, c.normal, sizeof g.normal) == 0) {
                ++same;
            } else {
                ++close;  // same surface, numbers rounded another way
                worst_gap = std::max(worst_gap, std::fabs(static_cast<double>(g.t) - c.t) / std::max(1e-30, std::fabs(static_cast<double>(c.t))));
                const double turn = (normal_of(g) - normal_of(c)).length();
                if (turn > 0.01) ++tilted;
                if (turn > 0.1) ++very_tilted;
            }
            if (g.triangle != gpu::kNothing && g.triangle < tables.triangles.size()) {
                ++met;
                const auto i = static_cast<std::uint32_t>(p % static_cast<std::size_t>(width));
                const auto j = static_cast<std::uint32_t>(p / static_cast<std::size_t>(width));
                const gpu::Ray ray = gpu::camera_ray(view, i, j);
                const double light = 0.1 + 0.9 * std::fabs(dot(normal_of(g), unit_vector(Vec3{ray.direction[0], ray.direction[1], ray.direction[2]})));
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
    std::printf("Same surface, same numbers to the last digit: %zu (%.3f %%)\n", same, 100.0 * static_cast<double>(same) / rays);
    std::printf("Same surface, numbers rounded another way: %zu (largest gap in distance: %.1e of it)\n", close, worst_gap);
    std::printf("  of which normals more than 0.01 apart: %zu (%.3f %%), more than 0.1 apart: %zu (%.4f %%)\n", tilted,
                100.0 * static_cast<double>(tilted) / rays, very_tilted, 100.0 * static_cast<double>(very_tilted) / rays);
    std::printf("Another triangle, material or side: %zu (%.4f %%)\n", other, 100.0 * static_cast<double>(other) / rays);

    const double per_hit = 100.0 / static_cast<double>(std::max<std::size_t>(1, engine_hits));
    std::printf("Single precision against the engine (first sample, %zu hits): another surface %.4f %%, normals more\n"
                "  than 0.01 apart %.3f %%, more than 0.1 apart %.3f %%\n",
                engine_hits, per_hit * static_cast<double>(engine_other), per_hit * static_cast<double>(engine_tilted),
                per_hit * static_cast<double>(engine_very_tilted));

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
