// The renderer on the graphics processor: for every sample of every pixel it makes the
// ray of the camera and follows it through the scene as the engine does (gpu/trace.wgsl):
// surfaces lit by the sun and the lamps, shadows, reflections, glass, sky, bounces, fog.
// The first samples are also computed here by the same tracer walking the same tables
// (gpu::trace) and compared. The samples are added up on the graphics processor, with
// what guides the removal of the grain; the sums are read back once, at the end, and the
// picture is developed as the engine's.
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
        "const MAX_DEPTH = " + std::to_string(tables.tracing.max_depth) + ";\n" + gpu::scene_constants(tables) + before +
        formulas + after;
    std::printf("Formulas: %zu, %s\n", tables.programs.size(), interpret ? "run one instruction at a time" : "translated into the shading language");
    const WGPUBuffer view_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Uniform, sizeof view, &view);
    const std::uint64_t light_bytes = pixels * sizeof(gpu::Light);
    const WGPUBuffer lights_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, light_bytes);
    const WGPUBuffer copy = gpu::make_buffer(*device, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, light_bytes);
    const std::uint64_t sums_bytes = pixels * sizeof(gpu::Sums);
    const WGPUBuffer sums_buffer = gpu::make_buffer(*device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, sums_bytes);
    const WGPUBuffer sums_copy = gpu::make_buffer(*device, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, sums_bytes);
    std::vector<gpu::Bound> buffers = gpu::scene_buffers(*device, tables, view_buffer);
    buffers.push_back({gpu::kLampsBinding, gpu::make_table(*device, tables.lamps)});
    buffers.push_back({gpu::kLightsBinding, lights_buffer, gpu::Use::Write});
    buffers.push_back({gpu::kSumsBinding, sums_buffer, gpu::Use::Write});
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

    std::size_t same = 0, close = 0, apart = 0, odd = 0;
    double gpu_seconds = 0, cpu_seconds = 0;
    Color gpu_sum{0, 0, 0}, cpu_sum{0, 0, 0};
    const unsigned thread_count = std::max(1u, std::thread::hardware_concurrency());
    std::vector<gpu::Light> expected(pixels);
    std::vector<gpu::Sums> sums, expected_sums(pixels);

    // The first samples: read back one by one, and compared.
    for (int s = 0; s < checked; ++s) {
        view.sample = static_cast<std::uint32_t>(s);
        const auto gpu_start = std::chrono::steady_clock::now();
        wgpuQueueWriteBuffer(device->queue, view_buffer, 0, &view, sizeof view);
        gpu::run(*device, program, groups_x, groups_y, lights_buffer, copy);
        if (!gpu::read_back(*device, copy, found)) return 1;
        gpu_seconds += seconds_since(gpu_start);

        // The same sample here, on every core.
        const auto cpu_start = std::chrono::steady_clock::now();
        std::atomic<int> next_row{0};
        auto worker = [&] {
            for (int j; (j = next_row.fetch_add(1)) < height;)
                for (int i = 0; i < width; ++i) {
                    Rng rng{0};
                    const gpu::Ray ray = gpu::camera_ray(view, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), rng);
                    const std::size_t p = static_cast<std::size_t>(j) * width + i;
                    gpu::Seen seen;
                    expected[p] = gpu::trace(tables, ray, rng, &seen);
                    gpu::add_sample(expected_sums[p], expected[p], seen);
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

    // What the checked samples add up to, guides included.
    std::size_t other_guides = 0;
    if (checked > 0) {
        gpu::copy_out(*device, sums_buffer, sums_copy);
        if (!gpu::read_back(*device, sums_copy, sums)) return 1;
        for (std::size_t p = 0; p < pixels; ++p) {
            const gpu::Sums& g = sums[p];
            const gpu::Sums& c = expected_sums[p];
            float gap = std::abs(g.on_surface - c.on_surface) + std::abs(g.depth - c.depth);
            for (int k = 0; k < 3; ++k)
                gap += std::abs(g.albedo[k] - c.albedo[k]) + std::abs(g.normal[k] - c.normal[k]) + std::abs(g.position[k] - c.position[k]);
            if (!(gap <= 0.01f * static_cast<float>(checked))) ++other_guides;
        }
    }

    // The other samples: only their sums come back, once they are all done.
    const auto rest_start = std::chrono::steady_clock::now();
    for (int s = checked; s < samples; ++s) {
        view.sample = static_cast<std::uint32_t>(s);
        wgpuQueueWriteBuffer(device->queue, view_buffer, 0, &view, sizeof view);
        gpu::run(*device, program, groups_x, groups_y);
        wgpuDevicePoll(device->device, false, nullptr);
    }
    gpu::copy_out(*device, sums_buffer, sums_copy);
    if (!gpu::read_back(*device, sums_copy, sums)) return 1;
    gpu_seconds += seconds_since(rest_start);

    const double rays = static_cast<double>(pixels) * samples, checked_rays = static_cast<double>(pixels) * checked;
    std::printf("Graphics processor: %.2f s for %d samples (%.1f million camera rays/s)\n", gpu_seconds, samples,
                rays / gpu_seconds / 1e6);
    if (checked > 0) {
        std::printf("Processor, %u threads, same tables: %.2f s for %d samples (%.1f million camera rays/s)\n", thread_count,
                    cpu_seconds, checked, checked_rays / cpu_seconds / 1e6);
        std::printf("Of the %.0f samples checked: same light to the last digit %.2f %%, within 1 %% %.2f %%, apart %.3f %%\n",
                    checked_rays, 100.0 * static_cast<double>(same) / checked_rays,
                    100.0 * static_cast<double>(close) / checked_rays, 100.0 * static_cast<double>(apart) / checked_rays);
        if (odd > 0) std::printf("Samples with an absurd value (left out below): %zu\n", odd);
        std::printf("Light summed over them: graphics processor / processor = %.5f %.5f %.5f\n", gpu_sum.x / cpu_sum.x,
                    gpu_sum.y / cpu_sum.y, gpu_sum.z / cpu_sum.z);
        std::printf("Pixels whose guides for the removal of the grain differ: %.3f %%\n",
                    100.0 * static_cast<double>(other_guides) / static_cast<double>(pixels));
    }

    RenderResult result = gpu::to_picture(sums, width, height, samples);
    Image& picture = result.image;
    const auto develop_start = std::chrono::steady_clock::now();
    develop(picture, result.guides, std::move(result.variance), develop_settings);
    std::printf("Picture developed in %.2f s\n", seconds_since(develop_start));
    if (!write_ppm(output, picture)) {
        std::fprintf(stderr, "cannot open %s for writing\n", output);
        return 1;
    }
    std::printf("Picture written to %s\n", output);
    // Samples on the edge of an object or of a shadow may fall on either side, and a
    // rounding may change which lamps get a shadow ray (about 2 % at night); more than
    // that would be a fault.
    return checked == 0 || static_cast<double>(apart) <= 0.03 * checked_rays ? 0 : 1;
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
