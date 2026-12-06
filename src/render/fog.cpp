#include "render/fog.h"

#include <cmath>

#include "core/vec3.h"

Fog load_fog(const Config& config, const Color& fill) {
    Fog fog;
    if (const auto fogs = config.all("fog"); !fogs.empty()) {
        const Section& s = *fogs.back();
        fog.on = true;
        fog.density = s.non_negative("density");
        fog.height = s.non_negative("height", 0.0);
        fog.base = s.number("base", 0.0);
        fog.color = s.has("color") ? s.vec3("color") : Color{1, 1, 1};
        fog.anisotropy = s.number("anisotropy", 0.0);
        if (!(fog.anisotropy > -1 && fog.anisotropy < 1)) s.fail("anisotropy", "must be between -1 and 1 (excluded)");
        fog.range = s.positive("range", 1000.0);
        // By default the fog is lit by the average light of the sky.
        fog.ambient = s.has("ambient") ? s.vec3("ambient") : 2.0 * fill;
    }
    return fog;
}
