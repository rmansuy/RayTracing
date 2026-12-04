#pragma once

// From the light computed for each pixel to the final picture, as a camera does it:
// grain removal, exposure, glow and diffraction rays, HDR look, lens defects, film
// response, film grain. The settings come from the [render] section.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "core/color.h"
#include "core/pixel_grid.h"
#include "core/math.h"
#include "image/denoise.h"
#include "image/filters.h"
#include "image/lens.h"
#include "image/tone.h"
#include "render/guide.h"
#include "scene/config.h"

struct DevelopSettings {
    double denoise = 0;  // strength of the grain removal (0 = none)
    int denoise_passes = 5;
    double exposure = 1;
    double bloom = 0, bloom_size = 0.012;
    double glare = 0, glare_size = 0.08, glare_angle = 15 * kPi / 180;
    int glare_rays = 3;
    double hdr = 0, hdr_detail = 0.3, hdr_size = 0.05, saturation = 1;
    double chromatic_aberration = 0, vignette = 0, grain = 0;
    bool film = true;  // tone = film (otherwise plain values)

    static DevelopSettings read(const Section& s);
};

// `guides` and `variance` are only used by the grain removal (they may be empty without it).
void develop(Image& image, const PixelGrid<Guide>& guides, PixelGrid<double> variance, const DevelopSettings& d);
