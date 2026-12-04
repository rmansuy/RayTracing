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
std::vector<Lamp> load_lamps(const Config& config);
