#pragma once

// Renders every pixel of the image, in parallel, by averaging many camera rays.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

#include "core/color.h"
#include "core/sampling.h"
#include "render/camera.h"
#include "render/guide.h"
#include "render/integrator.h"
#include "render/world.h"

struct RenderResult {
    std::vector<Color> image;      // light received by each pixel (row by row)
    std::vector<Guide> guides;     // what each pixel shows (empty without `with_guides`)
    std::vector<double> variance;  // how noisy each pixel is (same)
};

// `with_guides`: also records what the pixels show, for the removal of the grain.
// Each row has its own random seed, so the image is identical on every run, whatever
// the number of threads. Progress is written to `progress`.
inline RenderResult render_image(const World& world, const Camera& camera, int width, int height,
                                 int samples_per_pixel, bool with_guides, unsigned thread_count,
                                 std::ostream& progress) {
    RenderResult out;
    out.image.resize(static_cast<std::size_t>(width) * height);
    out.guides.resize(with_guides ? out.image.size() : 0);
    out.variance.resize(out.guides.size());
    std::vector<Color>& image = out.image;
    std::vector<Guide>& guides = out.guides;
    std::vector<double>& variance = out.variance;

    // The first samples of a pixel are spread on a regular grid (cleaner edges).
    const int grid = static_cast<int>(std::sqrt(static_cast<double>(samples_per_pixel)));

    std::atomic<int> next_row{0}, rows_done{0};
    std::mutex progress_mutex;
    auto worker = [&] {
        for (int j; (j = next_row.fetch_add(1)) < height;) {
            Rng rng{static_cast<Rng::result_type>(1000 + j)};
            for (int i = 0; i < width; ++i) {
                Color sum{0, 0, 0};
                Guide seen;          // sums over the samples that met a surface
                int on_surface = 0;
                double sum_l = 0, sum_l2 = 0;
                for (int s = 0; s < samples_per_pixel; ++s) {
                    double du = random_double(rng), dv = random_double(rng);
                    if (s < grid * grid) {
                        du = (s % grid + du) / grid;
                        dv = (s / grid + dv) / grid;
                    }
                    // The lens point is drawn before the moment of the exposure (same random
                    // sequence as always: images stay identical from one version to the next).
                    Ray ray = camera.ray(i, j, du, dv, 0.0, rng);
                    // Each sample is taken at its own moment of the exposure, spread evenly.
                    ray.time = (s * 7919LL % samples_per_pixel + random_double(rng)) / samples_per_pixel - 0.5;
                    Guide guide;
                    const Color c = trace(world, ray, Path{}, rng, guides.empty() ? nullptr : &guide);
                    if (!std::isfinite(c.x + c.y + c.z)) continue;
                    sum += c;
                    if (guides.empty()) continue;
                    const double l = luminance(c);
                    sum_l += l;
                    sum_l2 += l * l;
                    if (guide.surface) {
                        ++on_surface;
                        seen.albedo += guide.albedo;
                        seen.normal += guide.normal;
                        seen.position += guide.position;
                        seen.depth += guide.depth;
                    }
                }
                const std::size_t pixel = static_cast<std::size_t>(j) * width + i;
                image[pixel] = sum / samples_per_pixel;
                if (!guides.empty()) {
                    const double n = samples_per_pixel, mean = sum_l / n;
                    variance[pixel] = std::max(0.0, sum_l2 / n - mean * mean) / n;
                    if (2 * on_surface > samples_per_pixel && seen.normal.length_squared() > 1e-12)
                        guides[pixel] = {true, seen.albedo / on_surface, unit_vector(seen.normal),
                                         seen.position / on_surface, seen.depth / on_surface};
                }
            }
            const int done = rows_done.fetch_add(1) + 1;
            if (done * 20 / height != (done - 1) * 20 / height) {
                const std::lock_guard<std::mutex> lock(progress_mutex);
                progress << '\r' << done * 100 / height << " %" << std::flush;
            }
        }
    };
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < std::max(1u, thread_count); ++t) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    return out;
}
