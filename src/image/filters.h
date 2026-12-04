#pragma once

// Whole-image filters: Gaussian blur, bloom, HDR look.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "core/color.h"

// Gaussian blur of an image (any pixel type that can be added and scaled).
// `sigma` is the width of the blur, in pixels.
template <class Pixel>
inline void gaussian_blur(std::vector<Pixel>& image, int width, int height, double sigma) {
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
    blur(image, pass, 1, 0);
    blur(pass, image, 0, 1);
}

// Soft glow around the parts of the image that are brighter than white, as a camera lens
// produces. `size` is the width of the glow, as a fraction of the image height.
inline void add_bloom(std::vector<Color>& image, int width, int height, double strength, double size) {
    auto excess = [](double c) { return std::clamp(c - 1.0, 0.0, 20.0); };
    std::vector<Color> bright(image.size());
    for (std::size_t i = 0; i < image.size(); ++i)
        bright[i] = {excess(image[i].x), excess(image[i].y), excess(image[i].z)};
    gaussian_blur(bright, width, height, size * height);
    for (std::size_t i = 0; i < image.size(); ++i) image[i] += strength * bright[i];
}

// "HDR photo" look (local tone mapping): the large differences of brightness between
// areas are reduced by `compress` (0 = unchanged, 1 = everything at the same level),
// while the small details are strengthened by `detail` (0 = unchanged). The areas are
// measured over `size` (fraction of the image height). `saturation` scales the colors.
inline void hdr_look(std::vector<Color>& image, int width, int height, double compress, double detail, double size,
              double saturation) {
    const double floor = 1e-4;
    std::vector<double> log_l(image.size()), base(image.size());
    double mean = 0;
    for (std::size_t i = 0; i < image.size(); ++i) {
        log_l[i] = std::log(luminance(image[i]) + floor);
        mean += log_l[i];
    }
    mean /= static_cast<double>(image.size());
    base = log_l;
    gaussian_blur(base, width, height, size * height);

    for (std::size_t i = 0; i < image.size(); ++i) {
        const double wanted = mean + (base[i] - mean) * (1 - compress) + (log_l[i] - base[i]) * (1 + detail);
        // Limited, so that the grain of very dark areas is not blown up.
        const double scale = std::clamp(std::exp(wanted - log_l[i]), 0.25, 6.0);
        Color c = scale * image[i];
        const double l = luminance(c);
        c = l * Color{1, 1, 1} + saturation * (c - l * Color{1, 1, 1});
        image[i] = {std::max(0.0, c.x), std::max(0.0, c.y), std::max(0.0, c.z)};
    }
}
