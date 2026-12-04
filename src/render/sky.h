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
    Sky(const Section& s, std::shared_ptr<const expr::Library> lib) : lib_(std::move(lib)) {
        if (s.has("image")) {
            // The path is relative to the folder of the scene file.
            const auto path = std::filesystem::path(s.file).parent_path() / s.text("image");
            image_ = HdrImage::load(path.string(), s.where_of("image"));
            rotation_ = s.number("image_rotation", 0.0) * kPi / 180.0;
            strength_ = s.number("image_strength", 1.0);
            limit_ = s.number("image_limit", 1e30);
            report_brightest(path.filename().string());
            return;
        }
        block_ = lib_->make_block({"x", "y", "z"}, s.lets());
        red_ = lib_->compile(s.text("red"), block_.names, s.where_of("red"));
        green_ = lib_->compile(s.text("green"), block_.names, s.where_of("green"));
        blue_ = lib_->compile(s.text("blue"), block_.names, s.where_of("blue"));
    }

    Color at(const Vec3& direction) const {
        if (image_.width > 0) return from_image(direction);
        double slots[expr::kMaxSlots];
        slots[0] = direction.x;
        slots[1] = direction.y;
        slots[2] = direction.z;
        lib_->run_block(block_, slots);
        return {std::max(0.0, lib_->run(red_, slots)), std::max(0.0, lib_->run(green_, slots)),
                std::max(0.0, lib_->run(blue_, slots))};
    }

private:
    // The photo is a panorama: its width covers a full turn, its height goes from
    // straight up (top row) to straight down. Its left edge is at the angle
    // image_rotation, turning from +X (front of the car) towards +Z.
    Color from_image(const Vec3& d) const {
        const double turn = (std::atan2(d.z, d.x) - rotation_) / (2 * kPi);
        const double fx = (turn - std::floor(turn)) * image_.width - 0.5;
        const double fy = (0.5 - std::asin(std::clamp(d.y, -1.0, 1.0)) / kPi) * image_.height - 0.5;
        const int x0 = static_cast<int>(std::floor(fx)), y0 = static_cast<int>(std::floor(fy));
        const double tx = fx - x0, ty = fy - y0;
        Color c{0, 0, 0};
        for (int j = 0; j < 2; ++j) {
            const int y = std::clamp(y0 + j, 0, image_.height - 1);
            for (int i = 0; i < 2; ++i) {
                const int x = ((x0 + i) % image_.width + image_.width) % image_.width;
                const float* p = &image_.rgb[(static_cast<std::size_t>(y) * image_.width + x) * 3];
                const double weight = (i ? tx : 1 - tx) * (j ? ty : 1 - ty);
                c += weight * Color{p[0], p[1], p[2]};
            }
        }
        c *= strength_;
        return {std::min(c.x, limit_), std::min(c.y, limit_), std::min(c.z, limit_)};
    }

    // Tells where the brightest point of the photo (normally the sun) ends up.
    void report_brightest(const std::string& name) const {
        std::size_t best = 0;
        double best_value = -1;
        for (std::size_t i = 0; i < image_.rgb.size(); i += 3) {
            const double v = image_.rgb[i] + image_.rgb[i + 1] + image_.rgb[i + 2];
            if (v > best_value) {
                best_value = v;
                best = i / 3;
            }
        }
        const double x = best % image_.width + 0.5, y = best / image_.width + 0.5;
        const double azimuth = (x / image_.width * 2 * kPi + rotation_) * 180 / kPi;
        const double height = (0.5 - y / image_.height) * 180;
        std::clog << "Sky image " << name << " (" << image_.width << 'x' << image_.height
                  << "): brightest point at azimuth " << std::lround(std::fmod(azimuth + 720, 360))
                  << " deg, height " << std::lround(height) << " deg\n";
    }

    std::shared_ptr<const expr::Library> lib_;
    expr::Library::Block block_;  // x, y, z (direction), then the "let" values of the section
    expr::Program red_, green_, blue_;
    HdrImage image_;
    double rotation_ = 0, strength_ = 1, limit_ = 1e30;
};
