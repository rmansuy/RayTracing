#include "image/develop.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "core/color.h"
#include "core/math.h"
#include "core/pixel_grid.h"
#include "image/denoise.h"
#include "image/filters.h"
#include "image/lens.h"
#include "image/tone.h"

void develop(Image& image, const PixelGrid<Guide>& guides, PixelGrid<double> variance, const DevelopSettings& d) {
    if (d.denoise > 0) denoise(image, guides, std::move(variance), d.denoise, d.denoise_passes);
    for (Color& c : image) c *= d.exposure;
    {
        Image rays;  // measured before the glow is added, so that it does not grow rays too
        if (d.glare > 0) rays = glare_layer(image, d.glare_rays, d.glare_size, d.glare_angle);
        if (d.bloom > 0) add_bloom(image, d.bloom, d.bloom_size);
        for (std::size_t i = 0; i < rays.size(); ++i) image[i] += d.glare * rays[i];
    }
    if (d.hdr > 0 || d.saturation != 1.0)
        hdr_look(image, d.hdr, d.hdr > 0 ? d.hdr_detail : 0.0, d.hdr_size, d.saturation);
    // Defects of the lens and of the film.
    if (d.chromatic_aberration > 0) chromatic_aberration(image, d.chromatic_aberration);
    if (d.vignette > 0) vignette(image, d.vignette);
    if (d.film) {
        for (Color& c : image) c = {filmic(c.x), filmic(c.y), filmic(c.z)};
    }
    if (d.grain > 0) film_grain(image, d.grain);
}

DevelopSettings DevelopSettings::read(const Section& s) {
    DevelopSettings d;
    d.denoise = s.non_negative("denoise", 0.0);
    d.denoise_passes = s.integer_between("denoise_passes", 1, 8, 5);
    d.exposure = s.number("exposure", 1.0);
    d.film = s.choice("tone", {"film", "plain"}, "film") == "film";
    d.bloom = s.number("bloom", 0.0);
    d.bloom_size = s.number("bloom_size", 0.012);
    d.glare = s.non_negative("glare", 0.0);
    d.glare_size = s.positive("glare_size", 0.08);
    d.glare_rays = s.integer_between("glare_rays", 1, 8, 3);
    d.glare_angle = s.number("glare_angle", 15.0) * kPi / 180.0;
    d.hdr = s.between("hdr", 0, 1, 0.0);
    d.hdr_detail = s.number("hdr_detail", 0.3);
    d.hdr_size = s.positive("hdr_size", 0.05);
    d.saturation = s.number("saturation", 1.0);
    d.chromatic_aberration = s.between("chromatic_aberration", 0, 0.05, 0.0);
    d.vignette = s.between("vignette", 0, 1, 0.0);
    d.grain = s.non_negative("grain", 0.0);
    return d;
}
