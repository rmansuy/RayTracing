#include "image/filters.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "core/color.h"

void add_bloom(Image& image, double strength, double size) {
    auto excess = [](double c) { return std::clamp(c - 1.0, 0.0, 20.0); };
    Image bright(image.width, image.height);
    for (std::size_t i = 0; i < image.size(); ++i)
        bright[i] = {excess(image[i].x), excess(image[i].y), excess(image[i].z)};
    gaussian_blur(bright, size * image.height);
    for (std::size_t i = 0; i < image.size(); ++i) image[i] += strength * bright[i];
}

void hdr_look(Image& image, double compress, double detail, double size, double saturation) {
    const double floor = 1e-4;
    PixelGrid<double> log_l(image.width, image.height);
    double mean = 0;
    for (std::size_t i = 0; i < image.size(); ++i) {
        log_l[i] = std::log(luminance(image[i]) + floor);
        mean += log_l[i];
    }
    mean /= static_cast<double>(image.size());
    PixelGrid<double> base = log_l;
    gaussian_blur(base, size * image.height);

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
