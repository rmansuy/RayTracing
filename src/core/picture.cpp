#include "core/picture.h"

#include <cmath>
#include <cstddef>

Color Picture::at(double u, double v) const {
    if (!(std::fabs(u) < 1e9 && std::fabs(v) < 1e9)) return {0, 0, 0};  // also rejects NaN
    // Pixel centers are at half-integers; the image wraps around.
    const double x = (u - std::floor(u)) * width - 0.5, y = (v - std::floor(v)) * height - 0.5;
    const double fx = std::floor(x), fy = std::floor(y);
    const double tx = x - fx, ty = y - fy;
    auto wrap = [](double i, int n) { return static_cast<std::size_t>((static_cast<int>(i) % n + n) % n); };
    const std::size_t x0 = wrap(fx, width), x1 = wrap(fx + 1, width), y0 = wrap(fy, height), y1 = wrap(fy + 1, height);
    auto pixel = [&](std::size_t px, std::size_t py) {
        const float* p = &rgb[(py * width + px) * 3];
        return Color{p[0], p[1], p[2]};
    };
    return (1 - ty) * ((1 - tx) * pixel(x0, y0) + tx * pixel(x1, y0)) + ty * ((1 - tx) * pixel(x0, y1) + tx * pixel(x1, y1));
}
