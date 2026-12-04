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
    Camera(const Section& cam, int width, int height) {
        look_from_ = cam.vec3("look_from");
        const Point3 look_at = cam.vec3("look_at");
        const double vfov = cam.number("fov");
        const Vec3 vup = cam.vec3("up");
        lens_radius_ = cam.number("aperture", 0.0) / 2;
        const double focus = cam.number("focus_distance", (look_from_ - look_at).length());
        if (focus <= 0) throw ConfigError(cam.where() + " the focus distance must be positive");

        const double viewport_height = 2.0 * std::tan(vfov * kPi / 180.0 / 2.0) * focus;
        const double viewport_width = viewport_height * (static_cast<double>(width) / height);

        const Vec3 w = unit_vector(look_from_ - look_at);  // camera looks along -w
        u_ = unit_vector(cross(vup, w));                    // camera right
        v_ = cross(w, u_);                                  // camera up

        // The pixels are laid out on the plane that is in focus.
        pixel_du_ = viewport_width * u_ / width;
        pixel_dv_ = viewport_height * -v_ / height;
        pixel00_ = look_from_ - focus * w - (width / 2.0) * pixel_du_ - (height / 2.0) * pixel_dv_;
    }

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
