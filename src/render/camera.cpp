#include "render/camera.h"

#include <cmath>

#include "core/math.h"
#include "core/vec3.h"

Camera::Camera(const Section& cam, int width, int height) {
    look_from_ = cam.vec3("look_from");
    const Point3 look_at = cam.vec3("look_at");
    const double vfov = cam.number("fov");
    const Vec3 vup = cam.vec3("up");
    lens_radius_ = cam.number("aperture", 0.0) / 2;
    const double focus = cam.positive("focus_distance", (look_from_ - look_at).length());
    if (!(focus > 0)) throw ConfigError(cam.where() + " 'look_from' and 'look_at' must be different points");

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
