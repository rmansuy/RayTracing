#pragma once

// Edge-preserving removal of the sampling grain, guided by what each pixel shows.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>
#include <vector>

#include "core/color.h"
#include "core/pixel_grid.h"
#include "image/filters.h"
#include "render/guide.h"

// Removes the grain left by the random sampling, without blurring the picture: each pixel
// is averaged with the neighbors that show the same surface (same color, same orientation,
// same plane), and only as much as the pixel is noisy (`variance` of its samples).
// Edge-avoiding wavelet filter, as in "SVGF". Sky and lights are left untouched.
void denoise(Image& image, const PixelGrid<Guide>& guides, PixelGrid<double> variance, double strength, int passes);
