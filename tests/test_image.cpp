// Image processing: HDR look, bloom, diffraction rays, lens defects, film grain,
// the whole development chain and PPM files.

#include <catch_amalgamated.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "core/color.h"
#include "core/pixel_grid.h"
#include "helpers.h"
#include "image/develop.h"
#include "image/filters.h"
#include "image/lens.h"
#include "image/ppm.h"
#include "image/tone.h"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;

namespace {

double total_light(const Image& image) {
    double sum = 0;
    for (const Color& c : image) sum += c.x + c.y + c.z;
    return sum;
}

// Left half dark, right half bright, in shades of orange.
Image two_halves(int w = 40, int h = 20) {
    Image image(w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) image.at(x, y) = x < w / 2 ? Color{0.02, 0.01, 0.005} : Color{2.0, 1.0, 0.5};
    return image;
}

}  // namespace

TEST_CASE("HDR look", "[image]") {
    SECTION("neutral settings leave the image as it is") {
        Image image = two_halves();
        const Image before = image;
        hdr_look(image, 0, 0, 0.1, 1);
        for (std::size_t i = 0; i < image.size(); ++i) REQUIRE_THAT(image[i].x, WithinAbs(before[i].x, 1e-12));
    }
    SECTION("compression brings dark and bright areas closer") {
        Image image = two_halves();
        hdr_look(image, 0.8, 0, 0.1, 1);
        const double before = luminance(Color{2.0, 1.0, 0.5}) / luminance(Color{0.02, 0.01, 0.005});
        const double after = luminance(image.at(35, 10)) / luminance(image.at(4, 10));
        CHECK(after < before / 4);
    }
    SECTION("saturation 0 gives shades of gray") {
        Image image = two_halves();
        hdr_look(image, 0, 0, 0.1, 0);
        CHECK_THAT(image.at(30, 5).x, WithinAbs(image.at(30, 5).z, 1e-12));
    }
}

TEST_CASE("Bloom and diffraction rays only come from what is brighter than white", "[image]") {
    Image dim(31, 31, Color{0.9, 0.9, 0.9});
    Image copy = dim;
    add_bloom(copy, 1.0, 0.1);
    CHECK(total_light(copy) == total_light(dim));
    CHECK(total_light(glare_layer(dim, 3, 0.2, 0)) == 0);

    Image spot(31, 31);
    spot.at(15, 15) = {11, 11, 11};
    Image bloomed = spot;
    add_bloom(bloomed, 1.0, 0.1);
    CHECK(bloomed.at(17, 15).x > 0);  // the glow spreads around the bright point
    CHECK_THAT(total_light(bloomed) - total_light(spot), WithinAbs(30, 1e-6));  // the excess (10 per color) is added once

    // One ray (two branches) along x: light to the left and right, nothing above.
    const Image rays = glare_layer(spot, 1, 0.3, 0);
    CHECK(rays.at(20, 15).x > 0);
    CHECK(rays.at(10, 15).x > 0);
    CHECK(rays.at(15, 20).x == 0);
    CHECK_THAT(total_light(rays), WithinAbs(30, 1e-9));
}

TEST_CASE("Lens defects and film grain", "[image]") {
    SECTION("chromatic aberration only moves colors away from the center") {
        Image image(41, 41);
        for (int y = 0; y < 41; ++y)
            for (int x = 0; x < 41; ++x) image.at(x, y) = Color{1, 1, 1} * (x % 2);
        const Image before = image;
        chromatic_aberration(image, 0.02);
        CHECK(image.at(20, 20).x == before.at(20, 20).x);
        CHECK(image.at(39, 20).y == before.at(39, 20).y);  // green is the reference
        CHECK(image.at(39, 20).x != before.at(39, 20).x);  // red and blue move near the borders
        CHECK(image.at(39, 20).z != before.at(39, 20).z);

        Image even(20, 10, Color{0.3, 0.4, 0.5});
        chromatic_aberration(even, 0.02);
        for (const Color& c : even) REQUIRE_THAT(c.x, WithinAbs(0.3, 1e-12));

        Image tiny(1, 1, Color{1, 1, 1});
        chromatic_aberration(tiny, 0.02);  // too small to do anything
        CHECK(tiny.at(0, 0).x == 1);
    }
    SECTION("film grain: fine, even, always the same") {
        Image a(64, 64, Color{0.2, 0.2, 0.2}), b = a;
        film_grain(a, 0.05);
        film_grain(b, 0.05);
        double mean = 0, spread = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            REQUIRE(a[i].x == b[i].x);
            REQUIRE(a[i].x >= 0);
            mean += a[i].x;
        }
        mean /= a.size();
        for (const Color& c : a) spread += (c.x - mean) * (c.x - mean);
        CHECK_THAT(mean, WithinAbs(0.2, 0.01));
        CHECK(std::sqrt(spread / a.size()) > 0.005);

        Image none(8, 8, Color{0.2, 0.2, 0.2});
        film_grain(none, 0);
        CHECK_THAT(none.at(3, 3).x, WithinAbs(0.2, 1e-12));
    }
}

TEST_CASE("Development settings", "[image][develop]") {
    const DevelopSettings plain = DevelopSettings::read(load_text("[render]\n").get("render"));
    CHECK(plain.exposure == 1);
    CHECK(plain.film);
    CHECK(plain.denoise == 0);

    const DevelopSettings d = DevelopSettings::read(load_text(
        "[render]\nexposure = 2\ntone = plain\nbloom = 0.5\nglare = 0.3\nglare_rays = 4\nglare_angle = 90\nhdr = 0.5\n"
        "vignette = 0.2\ngrain = 0.01\nchromatic_aberration = 0.001\ndenoise = 1\ndenoise_passes = 3\n").get("render"));
    CHECK(d.exposure == 2);
    CHECK_FALSE(d.film);
    CHECK(d.glare_rays == 4);
    CHECK_THAT(d.glare_angle, WithinAbs(kPi / 2, 1e-12));
    CHECK(d.denoise_passes == 3);

    auto error = [](const std::string& line) {
        return [=] { DevelopSettings::read(load_text("[render]\n" + line + "\n").get("render")); };
    };
    CHECK_THROWS_WITH(error("tone = sepia")(), ContainsSubstring("'tone' must be film or plain"));
    CHECK_THROWS_WITH(error("glare_rays = 9")(), ContainsSubstring("'glare_rays' must be between 1 and 8"));
    CHECK_THROWS_WITH(error("glare_size = 0")(), ContainsSubstring("'glare_size' must be positive"));
    CHECK_THROWS_WITH(error("chromatic_aberration = 0.1")(), ContainsSubstring("'chromatic_aberration' must be"));
    CHECK_THROWS_WITH(error("vignette = 2")(), ContainsSubstring("'vignette' must be between"));
    CHECK_THROWS_WITH(error("grain = -1")(), ContainsSubstring("'grain' cannot be negative"));
    CHECK_THROWS_WITH(error("denoise = -1")(), ContainsSubstring("'denoise' cannot be negative"));
    CHECK_THROWS_WITH(error("denoise_passes = 0")(), ContainsSubstring("'denoise_passes' must be between"));
    CHECK_THROWS_WITH(error("hdr = 2")(), ContainsSubstring("'hdr' must be between"));
    CHECK_THROWS_WITH(error("hdr_size = 0")(), ContainsSubstring("'hdr_size' must be positive"));
}

TEST_CASE("The development chain", "[image][develop]") {
    SECTION("plain tone: only the exposure") {
        DevelopSettings d;
        d.exposure = 2;
        d.film = false;
        Image image(4, 4, Color{0.1, 0.2, 0.3});
        develop(image, {}, {}, d);
        CHECK_THAT(image.at(1, 1).z, WithinAbs(0.6, 1e-12));
    }
    SECTION("every step switched on keeps values displayable") {
        DevelopSettings d;
        d.denoise = 1;
        d.bloom = 0.5;
        d.glare = 0.3;
        d.hdr = 0.5;
        d.saturation = 1.2;
        d.chromatic_aberration = 0.002;
        d.vignette = 0.3;
        d.grain = 0.02;
        Image image = two_halves(32, 16);
        image.at(25, 8) = {50, 50, 50};
        PixelGrid<Guide> guides(32, 16, Guide{true, {0.5, 0.5, 0.5}, {0, 0, 1}, {0, 0, 0}, 4.0});
        develop(image, guides, PixelGrid<double>(32, 16, 0.01), d);
        for (const Color& c : image) {
            REQUIRE(c.x >= 0);
            REQUIRE(c.x <= 1);
        }
        CHECK(image.at(28, 8).x > image.at(4, 8).x);
    }
}

TEST_CASE("PPM files", "[image][ppm]") {
    const auto path = std::filesystem::temp_directory_path() / "raytracing_test_image.ppm";
    Image image(3, 2);
    image.at(0, 0) = {1, 0, 0};
    image.at(2, 1) = {0, 0, 1};
    image.at(1, 0) = {0.5, 0.5, 0.5};
    REQUIRE(write_ppm(path.string(), image));
    std::ifstream in(path, std::ios::binary);
    const std::string data{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::filesystem::remove(path);
    const std::string header = "P6\n3 2\n255\n";
    REQUIRE(data.size() == header.size() + 3 * 2 * 3);
    CHECK(data.substr(0, header.size()) == header);
    auto byte = [&](int pixel, int channel) { return static_cast<unsigned char>(data[header.size() + pixel * 3 + channel]); };
    CHECK(byte(0, 0) == 255);
    CHECK(byte(0, 1) == 0);
    CHECK(byte(1, 0) == to_byte(0.5));
    CHECK(byte(5, 2) == 255);

    CHECK_FALSE(write_ppm("/nonexistent_folder/image.ppm", image));
}
