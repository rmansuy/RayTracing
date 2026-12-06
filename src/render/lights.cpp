#include "render/lights.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "core/math.h"
#include "core/vec3.h"
#include "scene/config.h"
#include "scene/scene_loader.h"

std::vector<Lamp> load_lamps(const Config& config) {
    std::vector<Lamp> lamps;
    for (const Section* s : config.all("light")) {
        auto add = [&] {
            Lamp lamp;
            lamp.position = s->vec3("position");
            lamp.power = s->number("intensity") * s->vec3("color");
            lamp.radius = s->positive("radius", 0.05);
            if (s->has("direction")) {
                lamp.spot = true;
                lamp.direction = unit_vector(s->vec3("direction"));
                const double cone = s->number("cone"), soft = s->number("cone_softness", 5.0);
                if (!(cone > 0 && cone < 180) || soft < 0) s->fail("cone", "must be between 0 and 180 degrees");
                lamp.cos_inner = std::cos(std::max(0.0, cone - soft) * kPi / 180.0);
                lamp.cos_outer = std::cos(std::min(179.9, cone + soft) * kPi / 180.0);
                if (lamp.cos_inner <= lamp.cos_outer) lamp.cos_inner = lamp.cos_outer + 1e-6;
            }
            if (s->has("cut_above")) {
                // "cut_above = degrees": slope above which the lamp sends nothing (negative =
                // below the horizontal), blurred over "cut_softness" degrees on each side.
                const double top = s->number("cut_above"), soft = std::max(0.01, s->number("cut_softness", 0.5));
                if (!(top > -89 && top < 89)) s->fail("cut_above", "must be between -89 and 89 degrees");
                lamp.cut = true;
                lamp.cut_low = std::sin((top - soft) * kPi / 180.0);
                lamp.cut_high = std::sin((top + soft) * kPi / 180.0);
            }
            if (const auto motion = motion_of(config, *s)) {
                if (motion->spin != 0) s->fail("motion", "a light can slide ('shift') but not spin");
                lamp.shift = motion->shift;
            }
            lamps.push_back(lamp);
            if (s->flag("mirror", false)) {
                lamp.position.z = -lamp.position.z;
                lamp.direction.z = -lamp.direction.z;
                lamps.push_back(lamp);
            }
        };
        s->repeated(add, 10000);
    }
    return lamps;
}
