#include "render/fog.h"

Fog load_fog(const Config& config, const Color& fill) {
    Fog fog;
    if (const auto fogs = config.all("fog"); !fogs.empty()) {
        const Section& s = *fogs.back();
        fog.on = true;
        fog.density = s.number("density");
        fog.height = s.number("height", 0.0);
        fog.base = s.number("base", 0.0);
        fog.color = s.has("color") ? s.vec3("color") : Color{1, 1, 1};
        fog.anisotropy = s.number("anisotropy", 0.0);
        fog.range = s.number("range", 1000.0);
        // By default the fog is lit by the average light of the sky.
        fog.ambient = s.has("ambient") ? s.vec3("ambient") : 2.0 * fill;
        if (fog.density < 0) throw ConfigError(s.where_of("density") + " 'density' cannot be negative");
        if (fog.height < 0) throw ConfigError(s.where_of("height") + " 'height' cannot be negative");
        if (!(fog.anisotropy > -1 && fog.anisotropy < 1))
            throw ConfigError(s.where_of("anisotropy") + " 'anisotropy' must be between -1 and 1 (excluded)");
        if (fog.range <= 0) throw ConfigError(s.where_of("range") + " 'range' must be positive");
    }
    return fog;
}
