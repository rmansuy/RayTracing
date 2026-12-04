#pragma once

// Defects of a real camera: diffraction rays, chromatic aberration, vignetting, film grain.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/color.h"
#include "core/math.h"
#include "image/filters.h"
#include "scene/expr.h"

// Thin rays of light around the very bright points, as the blades of a lens diaphragm
// produce (diffraction). `rays` lines cross each bright point; `size` is their length,
// as a fraction of the image height; `angle` (radians) turns the whole star.
inline std::vector<Color> glare_layer(const std::vector<Color>& image, int width, int height, int rays, double size,
                               double angle) {
    std::vector<Color> layer(image.size());
    const double reach = std::max(1.0, size * height / 3);  // the rays fade by e^-1 every `reach` pixels
    const int radius = static_cast<int>(std::ceil(4 * reach));
    double total = 0;
    for (int k = -radius; k <= radius; ++k) total += std::exp(-std::abs(k) / reach);
    auto excess = [](double c) { return std::clamp(c - 1.0, 0.0, 20.0); };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const Color& c = image[static_cast<std::size_t>(y) * width + x];
            const Color bright{excess(c.x), excess(c.y), excess(c.z)};
            if (brightest(bright) <= 0) continue;
            for (int r = 0; r < rays; ++r) {
                const double a = angle + kPi * r / rays, dx = std::cos(a), dy = std::sin(a);
                for (int k = -radius; k <= radius; ++k) {
                    const int qx = static_cast<int>(std::lround(x + k * dx));
                    const int qy = static_cast<int>(std::lround(y + k * dy));
                    if (qx < 0 || qy < 0 || qx >= width || qy >= height) continue;
                    layer[static_cast<std::size_t>(qy) * width + qx] +=
                        (std::exp(-std::abs(k) / reach) / (total * rays)) * bright;
                }
            }
        }
    }
    return layer;
}

// Colored fringes towards the corners (the lens does not bend every color alike): the
// red image is slightly larger than the green one, the blue one slightly smaller.
// `amount` is the difference of size (0.002 = 0.2 %).
inline void chromatic_aberration(std::vector<Color>& image, int width, int height, double amount) {
    const std::vector<Color> before = image;
    const double cx = (width - 1) / 2.0, cy = (height - 1) / 2.0;
    auto sample = [&](double x, double y) {  // bilinear
        x = std::clamp(x, 0.0, width - 1.0);
        y = std::clamp(y, 0.0, height - 1.0);
        const int x0 = std::min(static_cast<int>(x), width - 2), y0 = std::min(static_cast<int>(y), height - 2);
        const double fx = x - x0, fy = y - y0;
        auto px = [&](int i, int j) -> const Color& { return before[static_cast<std::size_t>(j) * width + i]; };
        return (1 - fy) * ((1 - fx) * px(x0, y0) + fx * px(x0 + 1, y0)) +
               fy * ((1 - fx) * px(x0, y0 + 1) + fx * px(x0 + 1, y0 + 1));
    };
    if (width < 2 || height < 2) return;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double dx = x - cx, dy = y - cy;
            Color& c = image[static_cast<std::size_t>(y) * width + x];
            c.x = sample(cx + dx / (1 + amount), cy + dy / (1 + amount)).x;
            c.z = sample(cx + dx * (1 + amount), cy + dy * (1 + amount)).z;
        }
    }
}

// Corners darker than the center, as with a real lens. `amount`: 0 = none, 1 = black corners.
inline void vignette(std::vector<Color>& image, int width, int height, double amount) {
    const double cx = (width - 1) / 2.0, cy = (height - 1) / 2.0, corner = cx * cx + cy * cy;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double r2 = ((x - cx) * (x - cx) + (y - cy) * (y - cy)) / corner;
            image[static_cast<std::size_t>(y) * width + x] *= 1 - amount * r2 * r2;  // gentle, then quick in the corners
        }
    }
}

// Film grain: fine, even noise added to the finished picture (values 0..1), a little
// stronger in the mid-tones. Always the same for a given image size.
inline void film_grain(std::vector<Color>& image, int width, int height, double amount) {
    std::vector<double> grain(image.size());
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            grain[static_cast<std::size_t>(y) * width + x] =
                expr::lattice_hash(x, y, 7919) * (2.0 / 4294967295.0) - 1.0;
    gaussian_blur(grain, width, height, 1.0);  // grains slightly larger than a pixel
    // Added to the values as the screen shows them (after gamma), so that the grain is
    // as visible in the shadows as in the lights, not stronger.
    auto shown = [](double c) { return std::pow(std::clamp(c, 0.0, 1.0), 1.0 / 2.2); };
    auto light = [](double c) { return std::pow(std::clamp(c, 0.0, 1.0), 2.2); };
    for (std::size_t i = 0; i < image.size(); ++i) {
        Color& c = image[i];
        const double l = shown(luminance(c));
        const double g = amount * 3.5 * grain[i] * (0.5 + 2.0 * l * (1 - l));
        c = {light(shown(c.x) + g), light(shown(c.y) + g), light(shown(c.z) + g)};
    }
}
