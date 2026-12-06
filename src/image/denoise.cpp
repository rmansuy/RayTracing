#include "image/denoise.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>
#include <vector>

#include "core/color.h"
#include "core/pixel_grid.h"
#include "image/filters.h"

void denoise(Image& image, const PixelGrid<Guide>& guides, PixelGrid<double> variance, double strength, int passes) {
    const int width = image.width, height = image.height;
    auto at = [&](int x, int y) { return image.index(x, y); };

    // Isolated dots far brighter than everything around them, on noisy pixels: brought back
    // to the level of their neighbors first, so that they do not spread.
    {
        const Image before = image;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t p = at(x, y);
                if (!guides[p].surface) continue;
                const double l = luminance(before[p]);
                if (!(variance[p] > 0.09 * l * l)) continue;
                double around = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int qx = x + dx, qy = y + dy;
                        if ((dx == 0 && dy == 0) || qx < 0 || qy < 0 || qx >= width || qy >= height) continue;
                        around = std::max(around, luminance(before[at(qx, qy)]));
                    }
                }
                if (l > 2 * around && l > 0) {
                    const double scale = 2 * around / l;
                    image[p] *= scale;
                    variance[p] *= scale * scale;
                }
            }
        }
    }
    gaussian_blur(variance, 1.0);

    const double kernel[3] = {3.0 / 8, 1.0 / 4, 1.0 / 16};
    Image next(width, height);
    PixelGrid<double> next_variance(width, height);
    for (int pass = 0; pass < passes; ++pass) {
        const int step = 1 << pass;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t p = at(x, y);
                const Guide& gp = guides[p];
                if (!gp.surface) {
                    next[p] = image[p];
                    next_variance[p] = variance[p];
                    continue;
                }
                const double lp = luminance(image[p]);
                const double tolerance = strength * 4 * std::sqrt(std::max(variance[p], 0.0)) + 1e-6;
                const double plane_tolerance = 0.01 * gp.depth + 0.005;
                const double albedo_p = gp.albedo.length_squared();
                Color sum{0, 0, 0};
                double weights = 0, sum_variance = 0;
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        const int qx = x + dx * step, qy = y + dy * step;
                        if (qx < 0 || qy < 0 || qx >= width || qy >= height) continue;
                        const std::size_t q = at(qx, qy);
                        const Guide& gq = guides[q];
                        if (!gq.surface) continue;
                        double w = kernel[std::abs(dx)] * kernel[std::abs(dy)];
                        if (q != p) {
                            const double facing = std::max(0.0, dot(gp.normal, gq.normal));
                            const double off_plane = std::abs(dot(gp.normal, gq.position - gp.position));
                            const double albedo_gap = (gp.albedo - gq.albedo).length_squared() /
                                                      (0.1 * std::max(albedo_p, gq.albedo.length_squared()) + 1e-4);
                            w *= std::pow(facing, 64) *
                                 std::exp(-off_plane / plane_tolerance - albedo_gap -
                                          std::abs(lp - luminance(image[q])) / tolerance);
                        }
                        sum += w * image[q];
                        sum_variance += w * w * variance[q];
                        weights += w;
                    }
                }
                next[p] = sum / weights;
                next_variance[p] = sum_variance / (weights * weights);
            }
        }
        std::swap(image, next);
        std::swap(variance, next_variance);
    }
}
