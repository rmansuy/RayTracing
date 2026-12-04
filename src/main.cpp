// RayTracing — small ray tracer.
// Reads a scene description (data/scene.txt by default), renders it and writes the
// image as a PPM file.
//
// Usage: raytracing [scene.txt] [output.ppm] [width] [samples_per_pixel]
//        (width and samples, when given, override the values of the scene file)
//        raytracing scene.txt --eval "formula" ...
//        (prints the value of formulas written with the names of the scene file)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

#include "image/develop.h"
#include "image/ppm.h"
#include "render/camera.h"
#include "render/renderer.h"
#include "render/world.h"
#include "scene/config.h"
#include "scene/scene_loader.h"

namespace {

int run(int argc, char* argv[]) {
    const char* scene_path = argc > 1 ? argv[1] : "data/scene.txt";
    const char* output = argc > 2 ? argv[2] : "render.ppm";

    const Config config = Config::load(scene_path);

    if (argc > 2 && std::string(argv[2]) == "--eval") {
        for (int i = 3; i < argc; ++i)
            std::cout << argv[i] << " = " << config.library().constant(argv[i], "command line") << '\n';
        return 0;
    }

    // Image size and samples (the command line overrides the file).
    const Section& render_cfg = config.get("render");
    int width = render_cfg.integer("width");
    int height = render_cfg.integer("height");
    int samples_per_pixel = render_cfg.integer("samples");
    if (width < 1 || height < 1) throw ConfigError(render_cfg.where() + " width and height must be positive");
    if (argc > 3) {  // keep the image proportions of the file
        const int w = std::max(16, std::atoi(argv[3]));
        height = std::max(1, static_cast<int>(std::lround(static_cast<double>(height) * w / width)));
        width = w;
    }
    if (argc > 4) samples_per_pixel = std::atoi(argv[4]);
    samples_per_pixel = std::max(1, samples_per_pixel);

    const DevelopSettings develop_settings = DevelopSettings::read(render_cfg);
    std::size_t triangles = 0;
    const World world = build_world(config, triangles);
    const Camera camera(config.get("camera"), width, height);
    config.report_unused(std::clog, kKnownSectionTypes);

    const unsigned thread_count = std::max(1u, std::thread::hardware_concurrency());
    std::clog << "Rendering " << scene_path << ": " << width << 'x' << height << ", " << samples_per_pixel
              << " samples/pixel, " << triangles << " triangles, " << world.lamps.size() << " lamps, "
              << thread_count << " threads\n";
    const auto start = std::chrono::steady_clock::now();

    RenderResult result = render_image(world, camera, width, height, samples_per_pixel,
                                       develop_settings.denoise > 0, thread_count, std::clog);
    develop(result.image, width, height, result.guides, std::move(result.variance), develop_settings);

    if (!write_ppm(output, result.image, width, height)) {
        std::cerr << "\rCannot open " << output << " for writing\n";
        return 1;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::clog << "\rDone in " << std::lround(seconds) << " s. Image written to " << output << '\n';
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const ConfigError& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
