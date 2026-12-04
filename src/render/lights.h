#pragma once

// Lamps of the [light] sections: point lights, spotlights, headlights with a cut-off.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "core/math.h"
#include "core/vec3.h"
#include "scene/config.h"
#include "scene/scene_loader.h"

// A lamp of the [light] sections: a small glowing ball, lighting in every direction or,
// with a direction, as a spotlight (headlights, street lamps).
struct Lamp {
    Point3 position;
    Color power;          // color * intensity: light received at 1 m, facing the lamp
    double radius = 0.05; // size of the ball: softness of the shadows
    bool spot = false;
    Vec3 direction{0, -1, 0};
    double cos_inner = 1, cos_outer = 1;  // full light inside the inner cone, none outside the outer one
    Vec3 shift{0, 0, 0};  // distance covered while the picture is taken (motion blur)
    bool cut = false;     // dipped headlight: nothing is sent above a given slope...
    double cut_low = 0, cut_high = 0;  // ...full light below `cut_low`, none above `cut_high` (sines)

    // Share of the lamp's light sent in the direction `out` (unit vector): 1 in the beam, 0 outside.
    double beam(const Vec3& out) const {
        double share = 1;
        if (spot) {
            const double c = dot(out, direction);
            if (c <= cos_outer) return 0;
            if (c < cos_inner) {
                const double s = (c - cos_outer) / (cos_inner - cos_outer);
                share = s * s * (3 - 2 * s);
            }
        }
        if (cut) {
            if (out.y >= cut_high) return 0;
            if (out.y > cut_low) {
                const double s = (cut_high - out.y) / (cut_high - cut_low);
                share *= s * s * (3 - 2 * s);
            }
        }
        return share;
    }
};


// [light] sections. "repeat = k n" makes n lamps (k = 0, 1, 2... in the formulas),
// "mirror = yes" adds the mirror image (z -> -z) of each one.
inline std::vector<Lamp> load_lamps(const Config& config) {
    std::vector<Lamp> lamps;
    const expr::Library& lib = config.library();
    for (const Section* s : config.all("light")) {
        auto add = [&] {
            Lamp lamp;
            lamp.position = s->vec3("position");
            lamp.power = s->number("intensity") * s->vec3("color");
            lamp.radius = s->number("radius", 0.05);
            if (lamp.radius <= 0) throw ConfigError(s->where_of("radius") + " 'radius' must be positive");
            if (s->has("direction")) {
                lamp.spot = true;
                lamp.direction = unit_vector(s->vec3("direction"));
                const double cone = s->number("cone"), soft = s->number("cone_softness", 5.0);
                if (!(cone > 0 && cone < 180) || soft < 0)
                    throw ConfigError(s->where_of("cone") + " 'cone' must be between 0 and 180 degrees");
                lamp.cos_inner = std::cos(std::max(0.0, cone - soft) * kPi / 180.0);
                lamp.cos_outer = std::cos(std::min(179.9, cone + soft) * kPi / 180.0);
                if (lamp.cos_inner <= lamp.cos_outer) lamp.cos_inner = lamp.cos_outer + 1e-6;
            }
            if (s->has("cut_above")) {
                // "cut_above = degrees": slope above which the lamp sends nothing (negative =
                // below the horizontal), blurred over "cut_softness" degrees on each side.
                const double top = s->number("cut_above"), soft = std::max(0.01, s->number("cut_softness", 0.5));
                if (!(top > -89 && top < 89)) throw ConfigError(s->where_of("cut_above") + " 'cut_above' must be between -89 and 89 degrees");
                lamp.cut = true;
                lamp.cut_low = std::sin((top - soft) * kPi / 180.0);
                lamp.cut_high = std::sin((top + soft) * kPi / 180.0);
            }
            if (const auto motion = motion_of(config, *s)) {
                if (motion->spin != 0)
                    throw ConfigError(s->where_of("motion") + " a light can slide ('shift') but not spin");
                lamp.shift = motion->shift;
            }
            lamps.push_back(lamp);
            if (s->flag("mirror", false)) {
                lamp.position.z = -lamp.position.z;
                lamp.direction.z = -lamp.direction.z;
                lamps.push_back(lamp);
            }
        };
        if (!s->has("repeat")) {
            add();
            continue;
        }
        const auto words = s->words("repeat");
        const std::string where = s->where_of("repeat");
        if (words.size() != 2) throw ConfigError(where + " 'repeat' expects a name and a count, e.g. repeat = k 5");
        const double count = lib.constant(words[1], where);
        if (!(count >= 1 && count <= 10000) || count != std::floor(count))
            throw ConfigError(where + " the count of 'repeat' must be a whole number, at least 1");
        for (int k = 0; k < static_cast<int>(count); ++k) {
            lib.set_loop_variable(words[0], k, where);
            add();
        }
        lib.clear_loop_variable(words[0]);
    }
    return lamps;
}
