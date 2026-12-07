#pragma once

// Sky of the [sky] section: formulas or a panoramic HDR photo.

#include <memory>
#include <string>

#include "scene/config.h"
#include "scene/expr.h"
#include "scene/hdr_image.h"

// Color of the sky in a direction: either a panoramic photo (key "image"), or the
// formulas "red", "green" and "blue" of the [sky] section.
class Sky {
public:
    Sky() = default;
    Sky(const Section& s, std::shared_ptr<const expr::Library> lib);

    Color at(const Vec3& direction) const;

    // What the sky is made of, for those who compute it themselves: the photo (width 0 if
    // there is none) with its angle, strength and ceiling, or the formula of the color.
    const HdrImage& image() const { return image_; }
    const expr::Procedure& formula() const { return color_; }
    double rotation() const { return rotation_; }
    double strength() const { return strength_; }
    double limit() const { return limit_; }

private:
    // The photo is a panorama: its width covers a full turn, its height goes from
    // straight up (top row) to straight down. Its left edge is at the angle
    // image_rotation, turning from +X (front of the car) towards +Z.
    Color from_image(const Vec3& d) const;

    // Tells where the brightest point of the photo (normally the sun) ends up.
    void report_brightest(const std::string& name) const;

    std::shared_ptr<const expr::Tables> tables_;
    expr::Procedure color_;  // of x, y, z (direction): gives red, green, blue
    HdrImage image_;
    double rotation_ = 0, strength_ = 1, limit_ = 1e30;
};
