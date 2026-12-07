// The renderer on the graphics processor: for every sample of every pixel it makes the
// ray of the camera and follows it through the scene as the engine does (gpu/trace.wgsl):
// surfaces lit by the sun and the lamps, shadows, reflections, glass, sky, bounces, fog.
// The first samples are also computed here by the same tracer walking the same tables
// (gpu::trace) and compared. The picture is then developed as the engine's, without the
// removal of the grain.
//
// Usage: gpu_render [scene.txt] [output.ppm] [width] [samples] [samples to check]
//        (width and samples, when given, override the values of the scene file)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/color.h"
#include "core/sampling.h"
#include "device.h"
#include "gpu/formula_wgsl.h"
#include "gpu/tables.h"
#include "gpu/tracer.h"
#include "image/develop.h"
#include "image/ppm.h"
#include "render/camera.h"
#include "render/world.h"
#include "scene/config.h"
#include "scene/scene_loader.h"
#include "scene_buffers.h"

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int run(int argc, char* argv[]) {
    const char* scene_path = argc > 1 ? argv[1] : "data/scene.txt";
    const char* output = argc > 2 ? argv[2] : "gpu_render.ppm";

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
    const int samples = std::clamp(argc > 4 ? std::atoi(argv[4]) : render_cfg.integer("samples"), 1, 65536);
    const int checked = std::clamp(argc > 5 ? std::atoi(argv[5]) : 2, 0, samples);
    DevelopSettings develop_settings = DevelopSettings::read(render_cfg);
    develop_settings.denoise = 0;  // the denoiser needs what the pixels show, not computed here

    std::size_t triangle_count = 0;
    const World world = build_world(config, triangle_count);
    const Camera camera(config.get("camera"), width, height);
    const gpu::Tables tables = gpu::flatten(world);
    gpu::View view = gpu::make_view(camera, width, height, samples, world.settings.epsilon);
    const std::size_t pixels = static_cast<std::size_t>(width) * height;

    const auto device = gpu::open_device();
    if (!device) return 1;
    std::printf("%s: %dx%d, %d samples/pixel, %zu triangles, %zu lamps, on %s through %s\n", scene_path, width, height,
                samples, tables.triangles.size(), tables.lamps.size(), device->name.c_str(), device->backend.c_str());

    // The formulas of the scene are translated into the shading language, unless asked
    // to run them one instruction at a time (slow; to check the translation).
    const bool interpret = std::getenv("GPU_INTERPRET") != nullptr;
    const std::string before = gpu::read_shaders({"gpu/rng.wgsl", "gpu/formula.wgsl"});
    const std::string formulas = interpret ? gpu::read_shaders({"gpu/formula_interpreter.wgsl"}) : gpu::formulas_to_wgsl(tables);
    const std::string after = gpu::read_shaders({"gpu/scene.wgsl", "gpu/trace.wgsl"});
    if (before.empty() || formulas.empty() || after.empty()) return 1;
    // The tracer keeps a ray waiting for each step of the longest chain: the shader is told its length.
    const std::string shader =
        "const MAX_DEPTH = " + std::to_string(tables.tracing.max_depth) + ";\n" + before + formulas + after;
    std::printf("Formulas: %zu, %s\n", tables.programs.size(), interpret ? "run one instruction at a time" : "translated into the shading language");
    const WGPUBuffer view_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Uniform, sizeof view, &view);
    const std::uint64_t light_bytes = pixels * sizeof(gpu::Light);
    const WGPUBuffer lights_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, light_bytes);
    const WGPUBuffer copy = gpu::make_buffer(*device, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, light_bytes);
    std::vector<gpu::Bound> buffers = gpu::scene_buffers(*device, tables, view_buffer);
    buffers.push_back({gpu::kLampsBinding, gpu::make_table(*device, tables.lamps)});
    buffers.push_back({gpu::kLightsBinding, lights_buffer, gpu::Use::Write});
    buffers.push_back({gpu::kTracingBinding, gpu::make_buffer(*device, WGPUBufferUsage_Uniform, sizeof tables.tracing, &tables.tracing),
                       gpu::Use::Constants});
    const auto compile_start = std::chrono::steady_clock::now();
    const gpu::Shader program = gpu::make_shader(*device, shader, buffers);
    if (!program) return 1;

    const auto groups_x = static_cast<std::uint32_t>((width + 7) / 8), groups_y = static_cast<std::uint32_t>((height + 7) / 8);
    std::vector<gpu::Light> found;
    // A first run that is not counted: the shader is only made ready when first used.
    gpu::run(*device, program, groups_x, groups_y, lights_buffer, copy);
    if (!gpu::read_back(*device, copy, found)) return 1;
    std::printf("Shader made ready in %.2f s\n", seconds_since(compile_start));

    Image picture(width, height);
    std::size_t same = 0, close = 0, apart = 0, odd = 0;
    double gpu_seconds = 0, cpu_seconds = 0;
    Color gpu_sum{0, 0, 0}, cpu_sum{0, 0, 0};
    const unsigned thread_count = std::max(1u, std::thread::hardware_concurrency());
    std::vector<gpu::Light> expected(pixels);

    for (int s = 0; s < samples; ++s) {
        view.sample = static_cast<std::uint32_t>(s);
        const auto gpu_start = std::chrono::steady_clock::now();
        wgpuQueueWriteBuffer(device->queue, view_buffer, 0, &view, sizeof view);
        gpu::run(*device, program, groups_x, groups_y, lights_buffer, copy);
        if (!gpu::read_back(*device, copy, found)) return 1;
        gpu_seconds += seconds_since(gpu_start);

        for (std::size_t p = 0; p < pixels; ++p) {
            const Color c{found[p].color[0], found[p].color[1], found[p].color[2]};
            if (std::isfinite(c.x + c.y + c.z)) picture[p] += c / samples;
        }
        if (s >= checked) continue;

        // The same sample here, on every core.
        const auto cpu_start = std::chrono::steady_clock::now();
        std::atomic<int> next_row{0};
        auto worker = [&] {
            for (int j; (j = next_row.fetch_add(1)) < height;)
                for (int i = 0; i < width; ++i) {
                    Rng rng{0};
                    const gpu::Ray ray = gpu::camera_ray(view, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), rng);
                    expected[static_cast<std::size_t>(j) * width + i] = gpu::trace(tables, ray, rng);
                }
        };
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < thread_count; ++t) threads.emplace_back(worker);
        for (auto& t : threads) t.join();
        cpu_seconds += seconds_since(cpu_start);

        for (std::size_t p = 0; p < pixels; ++p) {
            const Color g{found[p].color[0], found[p].color[1], found[p].color[2]};
            const Color c{expected[p].color[0], expected[p].color[1], expected[p].color[2]};
            // A sample that is not a plausible amount of light on either side: counted apart
            // (and reported), so that it does not hide everything else in the sums.
            const auto absurd = [](const Color& v) { return !(brightest(v) < 1e6) || !(v.x + v.y + v.z > -1); };
            if (absurd(g) || absurd(c)) {
                ++odd;
                continue;
            }
            gpu_sum += g;
            cpu_sum += c;
            const double gap = (g - c).length();
            if (gap == 0 && found[p].met == expected[p].met) {
                ++same;
            } else if (gap <= 0.001 + 0.01 * c.length()) {
                ++close;
            } else {
                ++apart;
            }
        }
    }

    const double rays = static_cast<double>(pixels) * samples, checked_rays = static_cast<double>(pixels) * checked;
    std::printf("Graphics processor: %.2f s for %d samples (%.1f million camera rays/s, results read back included)\n",
                gpu_seconds, samples, rays / gpu_seconds / 1e6);
    if (checked > 0) {
        std::printf("Processor, %u threads, same tables: %.2f s for %d samples (%.1f million camera rays/s)\n", thread_count,
                    cpu_seconds, checked, checked_rays / cpu_seconds / 1e6);
        std::printf("Of the %.0f samples checked: same light to the last digit %.2f %%, within 1 %% %.2f %%, apart %.3f %%\n",
                    checked_rays, 100.0 * static_cast<double>(same) / checked_rays,
                    100.0 * static_cast<double>(close) / checked_rays, 100.0 * static_cast<double>(apart) / checked_rays);
        if (odd > 0) std::printf("Samples with an absurd value (left out below): %zu\n", odd);
        std::printf("Light summed over them: graphics processor / processor = %.5f %.5f %.5f\n", gpu_sum.x / cpu_sum.x,
                    gpu_sum.y / cpu_sum.y, gpu_sum.z / cpu_sum.z);
    }

    develop(picture, PixelGrid<Guide>{}, PixelGrid<double>{}, develop_settings);
    if (!write_ppm(output, picture)) {
        std::fprintf(stderr, "cannot open %s for writing\n", output);
        return 1;
    }
    std::printf("Picture written to %s\n", output);
    // Samples on the edge of an object or of a shadow may fall on either side; more
    // than that would be a fault.
    return checked == 0 || static_cast<double>(apart) <= checked_rays / 100 ? 0 : 1;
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
