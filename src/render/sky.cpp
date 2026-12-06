#include "render/sky.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

#include "core/color.h"
#include "core/math.h"
#include "scene/expr.h"

Sky::Sky(const Section& s, std::shared_ptr<const expr::Library> lib) {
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
    auto channel = [&](const char* key) { return expr::Let{"", s.text(key), s.where_of(key)}; };
    color_ = lib->procedure({"x", "y", "z"}, s.lets(), {channel("red"), channel("green"), channel("blue")});
    tables_ = lib->tables();
}

Color Sky::at(const Vec3& direction) const {
    if (image_.width > 0) return from_image(direction);
    double slots[expr::kMaxSlots];
    slots[0] = direction.x;
    slots[1] = direction.y;
    slots[2] = direction.z;
    expr::run(color_.program, *tables_, slots);
    const double* rgb = slots + color_.results;
    return {std::max(0.0, rgb[0]), std::max(0.0, rgb[1]), std::max(0.0, rgb[2])};
}

Color Sky::from_image(const Vec3& d) const {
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

void Sky::report_brightest(const std::string& name) const {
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
