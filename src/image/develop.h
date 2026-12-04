#pragma once

// From the light computed for each pixel to the final picture, as a camera does it:
// grain removal, exposure, glow and diffraction rays, HDR look, lens defects, film
// response, film grain. The settings come from the [render] section.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "core/color.h"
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

    static DevelopSettings read(const Section& s) {
        DevelopSettings d;
        d.exposure = s.number("exposure", 1.0);
        const std::string tone = s.has("tone") ? s.text("tone") : "film";
        if (tone != "film" && tone != "plain") throw ConfigError(s.where_of("tone") + " 'tone' must be film or plain");
        d.film = tone == "film";
        d.bloom = s.number("bloom", 0.0);
        d.bloom_size = s.number("bloom_size", 0.012);
        d.hdr = s.number("hdr", 0.0);
        d.hdr_detail = s.number("hdr_detail", 0.3);
        d.hdr_size = s.number("hdr_size", 0.05);
        d.saturation = s.number("saturation", 1.0);
        d.glare = s.number("glare", 0.0);
        d.glare_size = s.number("glare_size", 0.08);
        d.glare_rays = s.integer("glare_rays", 3);
        d.glare_angle = s.number("glare_angle", 15.0) * kPi / 180.0;
        d.chromatic_aberration = s.number("chromatic_aberration", 0.0);
        d.vignette = s.number("vignette", 0.0);
        d.grain = s.number("grain", 0.0);
        if (d.glare < 0 || d.glare_size <= 0 || d.glare_rays < 1 || d.glare_rays > 8)
            throw ConfigError(s.where_of("glare") + " 'glare' needs a positive size and 1 to 8 rays");
        if (d.chromatic_aberration < 0 || d.chromatic_aberration > 0.05)
            throw ConfigError(s.where_of("chromatic_aberration") + " 'chromatic_aberration' must be between 0 and 0.05");
        if (d.vignette < 0 || d.vignette > 1)
            throw ConfigError(s.where_of("vignette") + " 'vignette' must be between 0 and 1");
        if (d.grain < 0) throw ConfigError(s.where_of("grain") + " 'grain' cannot be negative");
        d.denoise = s.number("denoise", 0.0);
        d.denoise_passes = s.integer("denoise_passes", 5);
        if (d.denoise < 0) throw ConfigError(s.where_of("denoise") + " 'denoise' cannot be negative");
        if (d.denoise_passes < 1 || d.denoise_passes > 8)
            throw ConfigError(s.where_of("denoise_passes") + " 'denoise_passes' must be between 1 and 8");
        if (d.hdr < 0 || d.hdr > 1) throw ConfigError(s.where_of("hdr") + " 'hdr' must be between 0 and 1");
        if (d.hdr_size <= 0) throw ConfigError(s.where_of("hdr_size") + " 'hdr_size' must be positive");
        return d;
    }
};

// `guides` and `variance` are only used by the grain removal (they may be empty without it).
inline void develop(std::vector<Color>& image, int width, int height, const std::vector<Guide>& guides,
                    std::vector<double> variance, const DevelopSettings& d) {
    if (d.denoise > 0) denoise(image, width, height, guides, std::move(variance), d.denoise, d.denoise_passes);
    for (Color& c : image) c *= d.exposure;
    {
        std::vector<Color> rays;  // measured before the glow is added, so that it does not grow rays too
        if (d.glare > 0) rays = glare_layer(image, width, height, d.glare_rays, d.glare_size, d.glare_angle);
        if (d.bloom > 0) add_bloom(image, width, height, d.bloom, d.bloom_size);
        for (std::size_t i = 0; i < rays.size(); ++i) image[i] += d.glare * rays[i];
    }
    if (d.hdr > 0 || d.saturation != 1.0)
        hdr_look(image, width, height, d.hdr, d.hdr > 0 ? d.hdr_detail : 0.0, d.hdr_size, d.saturation);
    // Defects of the lens and of the film.
    if (d.chromatic_aberration > 0) chromatic_aberration(image, width, height, d.chromatic_aberration);
    if (d.vignette > 0) vignette(image, width, height, d.vignette);
    if (d.film) {
        for (Color& c : image) c = {filmic(c.x), filmic(c.y), filmic(c.z)};
    }
    if (d.grain > 0) film_grain(image, width, height, d.grain);
}
