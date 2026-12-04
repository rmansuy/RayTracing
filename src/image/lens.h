#pragma once

// Defects of a real camera: diffraction rays, chromatic aberration, vignetting, film grain.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/color.h"
#include "core/pixel_grid.h"
#include "core/math.h"
#include "image/filters.h"
#include "scene/expr.h"

// Thin rays of light around the very bright points, as the blades of a lens diaphragm
// produce (diffraction). `rays` lines cross each bright point; `size` is their length,
// as a fraction of the image height; `angle` (radians) turns the whole star.
Image glare_layer(const Image& image, int rays, double size, double angle);

// Colored fringes towards the corners (the lens does not bend every color alike): the
// red image is slightly larger than the green one, the blue one slightly smaller.
// `amount` is the difference of size (0.002 = 0.2 %).
void chromatic_aberration(Image& image, double amount);

// Corners darker than the center, as with a real lens. `amount`: 0 = none, 1 = black corners.
void vignette(Image& image, double amount);

// Film grain: fine, even noise added to the finished picture (values 0..1), a little
// stronger in the mid-tones. Always the same for a given image size.
void film_grain(Image& image, double amount);
