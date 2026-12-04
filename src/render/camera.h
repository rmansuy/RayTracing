#pragma once

// Camera of the [camera] section: where the eye is, where it looks, field of view and
// depth of field. Turns a position inside a pixel into a ray.

#include <cmath>

#include "core/math.h"
#include "core/ray.h"
#include "core/sampling.h"
#include "core/vec3.h"
#include "scene/config.h"

class Camera {
public:
    // Placed at look_from, aimed at look_at, vertical field of view in degrees. With an
    // aperture, only what lies at the focus distance is perfectly sharp.
    Camera(const Section& cam, int width, int height);

    // Ray through the point (i + du, j + dv) of the image, du and dv in [0, 1), at the
    // given moment of the exposure. Draws a point of the lens when there is an aperture.
    Ray ray(int i, int j, double du, double dv, double time, Rng& rng) const {
        const Point3 target = pixel00_ + (i + du) * pixel_du_ + (j + dv) * pixel_dv_;
        Point3 origin = look_from_;
        if (lens_radius_ > 0) {
            double lx, ly;
            random_in_unit_disc(rng, lx, ly);
            origin += lens_radius_ * (lx * u_ + ly * v_);
        }
        return Ray{origin, target - origin, time};
    }

private:
    Point3 look_from_, pixel00_;
    Vec3 u_, v_, pixel_du_, pixel_dv_;
    double lens_radius_ = 0;
};
