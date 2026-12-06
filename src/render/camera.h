#pragma once

// Camera of the [camera] section: where the eye is, where it looks, field of view and
// depth of field. Turns a position inside a pixel into a ray.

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

    // The numbers the rays are made of, for those who make the rays themselves.
    const Point3& look_from() const { return look_from_; }
    const Point3& pixel00() const { return pixel00_; }  // corner of the first pixel, on the plane in focus
    const Vec3& pixel_du() const { return pixel_du_; }  // from a pixel to the next one, and to the one below
    const Vec3& pixel_dv() const { return pixel_dv_; }
    const Vec3& lens_u() const { return u_; }           // unit vectors across the lens
    const Vec3& lens_v() const { return v_; }
    double lens_radius() const { return lens_radius_; }

private:
    Point3 look_from_, pixel00_;
    Vec3 u_, v_, pixel_du_, pixel_dv_;
    double lens_radius_ = 0;
};
