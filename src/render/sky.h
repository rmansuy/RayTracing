#pragma once

// Sky of the [sky] section: formulas or a panoramic HDR photo.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#include "core/color.h"
#include "core/math.h"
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

private:
    // The photo is a panorama: its width covers a full turn, its height goes from
    // straight up (top row) to straight down. Its left edge is at the angle
    // image_rotation, turning from +X (front of the car) towards +Z.
    Color from_image(const Vec3& d) const;

    // Tells where the brightest point of the photo (normally the sun) ends up.
    void report_brightest(const std::string& name) const;

    std::shared_ptr<const expr::Library> lib_;
    expr::Library::Block block_;  // x, y, z (direction), then the "let" values of the section
    expr::Program red_, green_, blue_;
    HdrImage image_;
    double rotation_ = 0, strength_ = 1, limit_ = 1e30;
};
