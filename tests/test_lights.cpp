// Loading of lamps, fog, sky photos (.hdr files).

#include <catch_amalgamated.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "core/math.h"
#include "helpers.h"
#include "render/fog.h"
#include "render/lights.h"
#include "render/sky.h"
#include "scene/hdr_image.h"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;

namespace {

std::vector<Lamp> lamps_of(const std::string& lights) { return load_lamps(load_text(kMinimalScene + lights)); }

double radians(double degrees) { return degrees * kPi / 180; }

// A temporary folder, removed with its files at the end of the test.
struct TempFolder {
    std::filesystem::path path;
    TempFolder() {
        static int counter = 0;
        path = std::filesystem::temp_directory_path() / ("raytracing_test_dir_" + std::to_string(counter++));
        std::filesystem::create_directories(path);
    }
    ~TempFolder() { std::filesystem::remove_all(path); }
    std::string file(const std::string& name, const std::string& content) const {
        std::ofstream(path / name, std::ios::binary) << content;
        return (path / name).string();
    }
};

std::string hdr_header(int width, int height) {
    return "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " + std::to_string(height) + " +X " + std::to_string(width) + "\n";
}

std::string bytes(std::initializer_list<int> values) {
    std::string s;
    for (int v : values) s += static_cast<char>(v);
    return s;
}

// Value stored by the RGBE byte `m` with the exponent byte `e`.
double rgbe(int m, int e) { return (m + 0.5) * std::ldexp(1.0, e - 136); }

}  // namespace

TEST_CASE("Lamps: point lights, spotlights and dipped headlights", "[lights]") {
    SECTION("point light") {
        const auto lamps = lamps_of("[light bulb]\nposition = 1 2 3\nintensity = 5\ncolor = 1 0.5 0.2\n");
        REQUIRE(lamps.size() == 1);
        CHECK(lamps[0].position.y == 2);
        CHECK_THAT(lamps[0].power.y, WithinAbs(2.5, 1e-12));
        CHECK(lamps[0].radius == 0.05);
        CHECK_FALSE(lamps[0].spot);
        CHECK(lamps[0].beam({0, 1, 0}) == 1);
    }
    SECTION("spotlight") {
        const auto lamps = lamps_of(
            "[light spot]\nposition = 0 0 0\nintensity = 1\ncolor = 1 1 1\ndirection = 0 0 2\ncone = 30\ncone_softness = 5\n");
        REQUIRE(lamps.size() == 1);
        CHECK(lamps[0].spot);
        CHECK_THAT(lamps[0].direction.z, WithinAbs(1, 1e-12));
        CHECK_THAT(lamps[0].cos_inner, WithinAbs(std::cos(radians(25)), 1e-12));
        CHECK_THAT(lamps[0].cos_outer, WithinAbs(std::cos(radians(35)), 1e-12));
        CHECK(lamps[0].beam({0, 0, 1}) == 1);
        CHECK(lamps[0].beam({0, 1, 0}) == 0);
    }
    SECTION("headlight cut-off") {
        const auto lamps = lamps_of(
            "[light low_beam]\nposition = 0 0 0\nintensity = 1\ncolor = 1 1 1\ndirection = 1 0 0\ncone = 40\n"
            "cut_above = -1\ncut_softness = 0.5\n");
        REQUIRE(lamps[0].cut);
        CHECK_THAT(lamps[0].cut_low, WithinAbs(std::sin(radians(-1.5)), 1e-12));
        CHECK_THAT(lamps[0].cut_high, WithinAbs(std::sin(radians(-0.5)), 1e-12));
    }
    SECTION("repeated, mirrored and moving lamps") {
        const auto lamps = lamps_of(
            "[motion drive]\nshift = -3 0 0\n"
            "[light row]\nrepeat = k 3\nposition = 10*k 5 2\nintensity = 1\ncolor = 1 1 1\nmirror = yes\nmotion = drive\n");
        REQUIRE(lamps.size() == 6);
        CHECK(lamps[2].position.x == 10);
        CHECK(lamps[2].position.z == 2);
        CHECK(lamps[3].position.z == -2);
        for (const Lamp& lamp : lamps) CHECK(lamp.shift.x == -3);
    }
}

TEST_CASE("Lamp errors", "[lights][errors]") {
    auto error_of = [](const std::string& extra) {
        const std::string text = "[light l]\nposition = 0 0 0\nintensity = 1\ncolor = 1 1 1\n" + extra;
        return [text] { lamps_of(text); };
    };
    CHECK_THROWS_WITH(error_of("radius = 0\n")(), ContainsSubstring("'radius' must be positive"));
    CHECK_THROWS_WITH(error_of("direction = 1 0 0\ncone = 200\n")(), ContainsSubstring("'cone' must be between"));
    CHECK_THROWS_WITH(error_of("cut_above = 95\n")(), ContainsSubstring("'cut_above' must be between"));
    CHECK_THROWS_WITH(error_of("repeat = k\n")(), ContainsSubstring("'repeat' expects a name and a count"));
    CHECK_THROWS_WITH(error_of("repeat = k 0\n")(), ContainsSubstring("must be a whole number"));
    CHECK_THROWS_WITH(lamps_of("[motion spin]\nspin = 30\n[light l]\nposition = 0 0 0\nintensity = 1\ncolor = 1 1 1\n"
                               "motion = spin\n"),
                      ContainsSubstring("can slide ('shift') but not spin"));
}

TEST_CASE("Fog settings", "[fog]") {
    const Color fill{0.1, 0.2, 0.3};
    CHECK_FALSE(load_fog(load_text(kMinimalScene), fill).on);

    const Fog fog = load_fog(load_text(kMinimalScene + "[fog]\ndensity = 0.05\nheight = 3\nbase = 1\nanisotropy = 0.6\n"
                                                       "range = 200\ncolor = 0.9 0.9 1\n"),
                             fill);
    CHECK(fog.on);
    CHECK(fog.density == 0.05);
    CHECK(fog.height == 3);
    CHECK(fog.base == 1);
    CHECK(fog.range == 200);
    CHECK(fog.color.z == 1);
    CHECK_THAT(fog.ambient.y, WithinAbs(0.4, 1e-12));  // twice the average light of the sky by default
    CHECK(load_fog(load_text(kMinimalScene + "[fog]\ndensity = 0.1\nambient = 1 2 3\n"), fill).ambient.z == 3);

    auto error = [&](const std::string& section) { return [=] { load_fog(load_text(kMinimalScene + section), fill); }; };
    CHECK_THROWS_WITH(error("[fog]\ndensity = -1\n")(), ContainsSubstring("'density' cannot be negative"));
    CHECK_THROWS_WITH(error("[fog]\ndensity = 1\nheight = -1\n")(), ContainsSubstring("'height' cannot be negative"));
    CHECK_THROWS_WITH(error("[fog]\ndensity = 1\nanisotropy = 1\n")(), ContainsSubstring("'anisotropy' must be between"));
    CHECK_THROWS_WITH(error("[fog]\ndensity = 1\nrange = 0\n")(), ContainsSubstring("'range' must be positive"));
}

TEST_CASE("HDR images: flat and run-length encoded rows", "[hdr]") {
    TempFolder dir;
    SECTION("flat rows") {
        const auto path = dir.file("flat.hdr", hdr_header(2, 1) + bytes({128, 64, 0, 129, 0, 0, 0, 0}));
        const HdrImage img = HdrImage::load(path, "test");
        REQUIRE(img.width == 2);
        REQUIRE(img.height == 1);
        CHECK_THAT(img.rgb[0], WithinAbs(rgbe(128, 129), 1e-6));
        CHECK_THAT(img.rgb[1], WithinAbs(rgbe(64, 129), 1e-6));
        CHECK(img.rgb[3] == 0);  // exponent 0: black
    }
    SECTION("encoded rows: runs and copied values") {
        // Width 8: red is one run of 8, green 8 copied values, blue a run, exponent a run.
        std::string row = bytes({2, 2, 0, 8});
        row += bytes({128 + 8, 100});
        row += bytes({8, 1, 2, 3, 4, 5, 6, 7, 8});
        row += bytes({128 + 8, 50});
        row += bytes({128 + 8, 130});
        const HdrImage img = HdrImage::load(dir.file("rle.hdr", hdr_header(8, 1) + row), "test");
        REQUIRE(img.width == 8);
        CHECK_THAT(img.rgb[0], WithinAbs(rgbe(100, 130), 1e-6));
        CHECK_THAT(img.rgb[7 * 3 + 1], WithinAbs(rgbe(8, 130), 1e-6));
        CHECK_THAT(img.rgb[5 * 3 + 2], WithinAbs(rgbe(50, 130), 1e-6));
    }
    SECTION("errors") {
        CHECK_THROWS_WITH(HdrImage::load((dir.path / "missing.hdr").string(), "here"), ContainsSubstring("cannot open"));
        CHECK_THROWS_WITH(HdrImage::load(dir.file("a.hdr", "P6\n"), "here"), ContainsSubstring("missing #? signature"));
        CHECK_THROWS_WITH(HdrImage::load(dir.file("b.hdr", "#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n"), "here"),
                          ContainsSubstring("only the RGBE format"));
        CHECK_THROWS_WITH(HdrImage::load(dir.file("c.hdr", "#?RADIANCE\n\n+Y 1 +X 1\n"), "here"),
                          ContainsSubstring("unsupported orientation"));
        CHECK_THROWS_WITH(HdrImage::load(dir.file("d.hdr", hdr_header(2, 2) + bytes({1, 2, 3})), "here"),
                          ContainsSubstring("file too short"));
        CHECK_THROWS_WITH(HdrImage::load(dir.file("e.hdr", hdr_header(8, 1) + bytes({2, 2, 0, 8, 128 + 9, 1})), "here"),
                          ContainsSubstring("bad run length"));
        CHECK_THROWS_WITH(HdrImage::load(dir.file("f.hdr", hdr_header(8, 1) + bytes({2, 2, 0, 8, 0})), "here"),
                          ContainsSubstring("bad run length"));
    }
}

TEST_CASE("Sky from a panoramic photo", "[hdr][sky]") {
    TempFolder dir;
    // 4 x 2 pixels, both rows alike: red, green, blue, gray around the horizon.
    std::string row = bytes({200, 0, 0, 129, 0, 200, 0, 129, 0, 0, 200, 129, 100, 100, 100, 129});
    dir.file("sky.hdr", hdr_header(4, 2) + row + row);
    std::string scene = kMinimalScene;
    scene.replace(scene.find("red = 0"), std::string("red = 0\ngreen = 0\nblue = 0").size(),
                  "image = sky.hdr\nimage_strength = 2\nimage_limit = 3");
    const Config config = load_text(scene, dir.path);
    std::ostringstream report;
    std::streambuf* const saved = std::clog.rdbuf(report.rdbuf());
    const Sky sky(config.get("sky"), config.shared_library());
    std::clog.rdbuf(saved);
    CHECK_THAT(report.str(), ContainsSubstring("sky.hdr (4x2): brightest point at azimuth"));

    // Pixel i is centered on the azimuth (i + 0.5) / 4 of a turn.
    auto towards = [](double turn) { return Vec3{std::cos(2 * kPi * turn), 0, std::sin(2 * kPi * turn)}; };
    const Color green = sky.at(towards(1.5 / 4));
    CHECK_THAT(green.y, WithinAbs(std::min(3.0, 2 * rgbe(200, 129)), 1e-5));  // limited to image_limit
    CHECK_THAT(green.x, WithinAbs(2 * rgbe(0, 129), 1e-5));
    const Color gray = sky.at(towards(3.5 / 4));
    CHECK_THAT(gray.z, WithinAbs(2 * rgbe(100, 129), 1e-5));
    // Halfway between the gray and the red pixel, across the seam of the panorama.
    const Color seam = sky.at(towards(0));
    CHECK_THAT(seam.x, WithinAbs(std::min(3.0, rgbe(200, 129) + rgbe(100, 129)), 1e-5));
}
