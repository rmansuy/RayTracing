#pragma once

// Renders every pixel of the image, in parallel, by averaging many camera rays.

#include "core/pixel_grid.h"
#include "render/camera.h"
#include "render/guide.h"
#include "render/world.h"

struct RenderResult {
    Image image;             // light received by each pixel
    PixelGrid<Guide> guides;      // what each pixel shows (empty without `with_guides`)
    PixelGrid<double> variance;   // how noisy each pixel is (same)
};

// `with_guides`: also records what the pixels show, for the removal of the grain.
// Each sample of each pixel has its own random numbers, so the image is identical on
// every run, whatever the number of threads. Progress is written to `progress`.
RenderResult render_image(const World& world, const Camera& camera, int width, int height,
                                 int samples_per_pixel, bool with_guides, unsigned thread_count,
                                 std::ostream& progress);
