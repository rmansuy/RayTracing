#include "geometry/objects.h"

#include <limits>

#include "core/color.h"

namespace {

// The ray as seen by a moving part at rest.
Ray at_rest(const Part& part, const Ray& r) {
    if (!part.moving) return r;
    return {part.motion.to_rest(r.origin, r.time), part.motion.direction_to_rest(r.direction, r.time), r.time};
}

}  // namespace

std::optional<Hit> closest_hit(const Scene& scene, const Ray& r, double t_min) {
    std::optional<Hit> best;
    double closest = std::numeric_limits<double>::infinity();
    for (const Part& part : scene.parts) {
        auto hit = part.mesh.intersect(at_rest(part, r), t_min, closest, scene.materials);
        if (!hit) continue;
        if (part.moving) {
            hit->point = r.at(hit->t);
            hit->normal = part.motion.direction_to_world(hit->normal, r.time);
        }
        closest = hit->t;
        best = hit;
    }
    return best;
}

Color transmittance(const Scene& scene, const Ray& r, double t_min, double t_max) {
    Color through{1, 1, 1};
    for (const Part& part : scene.parts) {
        if (!part.shadow) continue;
        through = through * part.mesh.transmittance(at_rest(part, r), t_min, t_max, scene.materials);
        if (brightest(through) <= 0) break;
    }
    return through;
}
