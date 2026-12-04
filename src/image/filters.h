#pragma once

// Whole-image filters: Gaussian blur, bloom, HDR look.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "core/color.h"
#include "core/pixel_grid.h"

// Gaussian blur of an image (any pixel type that can be added and scaled).
// `sigma` is the width of the blur, in pixels.
template <class Pixel>
inline void gaussian_blur(PixelGrid<Pixel>& image, double sigma) {
    const int width = image.width, height = image.height;
    sigma = std::max(1.0, sigma);
    const int radius = static_cast<int>(std::ceil(3 * sigma));
    std::vector<double> kernel(radius + 1);
    double total = 0;
    for (int i = 0; i <= radius; ++i) {
        kernel[i] = std::exp(-0.5 * i * i / (sigma * sigma));
        total += (i == 0 ? 1 : 2) * kernel[i];
    }
    for (double& k : kernel) k /= total;

    std::vector<Pixel> pass(image.size());
    auto blur = [&](const std::vector<Pixel>& from, std::vector<Pixel>& to, int step_x, int step_y) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                Pixel sum{};
                for (int k = -radius; k <= radius; ++k) {
                    const int sx = std::clamp(x + k * step_x, 0, width - 1);
                    const int sy = std::clamp(y + k * step_y, 0, height - 1);
                    sum += kernel[std::abs(k)] * from[static_cast<std::size_t>(sy) * width + sx];
                }
                to[static_cast<std::size_t>(y) * width + x] = sum;
            }
        }
    };
    blur(image.data, pass, 1, 0);
    blur(pass, image.data, 0, 1);
}

// Soft glow around the parts of the image that are brighter than white, as a camera lens
// produces. `size` is the width of the glow, as a fraction of the image height.
void add_bloom(Image& image, double strength, double size);

// "HDR photo" look (local tone mapping): the large differences of brightness between
// areas are reduced by `compress` (0 = unchanged, 1 = everything at the same level),
// while the small details are strengthened by `detail` (0 = unchanged). The areas are
// measured over `size` (fraction of the image height). `saturation` scales the colors.
void hdr_look(Image& image, double compress, double detail, double size, double saturation);
