// PNG reader: every pixel format and every kind of compressed block, on small files
// written by tests/data/make_png.py (the pictures follow formulas repeated here).

#include <catch_amalgamated.hpp>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "core/vec3.h"
#include "scene/expr.h"
#include "scene/png_image.h"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;

namespace {

const std::string kFolder = "tests/data/";

PngImage load(const std::string& name, bool color = false) {
    return PngImage::load(kFolder + name + ".png", "test:", color);
}

std::vector<unsigned char> bytes_of(const std::string& name) {
    std::ifstream in(kFolder + name + ".png", std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

double small_value(int x, int y, int c, int depth) {
    return depth == 8 ? (x * 7 + y * 13 + c * 29) % 256 / 255.0 : (x * 1237 + y * 4099 + c * 977) % 65536 / 65535.0;
}

double large_value(std::uint32_t x, std::uint32_t y, std::uint32_t c) {
    std::uint32_t h = x * 374761393u + y * 668265263u + c * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return ((h >> 24) % 7) * (1 + (h >> 16) % 5) / 255.0;
}

// Checks every pixel of a 13 x 9 file; `grey`: the three colors repeat the first value.
void check_small(const std::string& name, int depth, bool grey) {
    INFO(name);
    const PngImage image = load(name);
    REQUIRE(image.width == 13);
    REQUIRE(image.height == 9);
    int wrong = 0;
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 13; ++x)
            for (int c = 0; c < 3; ++c)
                if (std::abs(image.rgb[(y * 13 + x) * 3 + c] - small_value(x, y, grey ? 0 : c, depth)) > 1e-6) ++wrong;
    CHECK(wrong == 0);
}

}  // namespace

TEST_CASE("PNG: every pixel format is read", "[png]") {
    check_small("grey8", 8, true);         // fixed codes
    check_small("grey16", 16, true);
    check_small("grey_alpha8", 8, true);   // stored without compression
    check_small("rgb8", 8, false);         // pixel data cut into two chunks
    check_small("rgb16", 16, false);
    check_small("rgba8", 8, false);
    check_small("rgba16", 16, false);

    const PngImage palette = load("palette8");
    int wrong = 0;
    for (int i = 0; i < 13 * 9; ++i)
        for (int c = 0; c < 3; ++c)
            if (std::abs(palette.rgb[i * 3 + c] - (i * (3 + 2 * c) % 256) / 255.0) > 1e-6) ++wrong;
    CHECK(wrong == 0);
}

TEST_CASE("PNG: a larger file, compressed with its own codes", "[png]") {
    const std::vector<unsigned char> file = bytes_of("large");
    // First block of the pixel data: kind 2 = codes described in the file itself.
    const std::string as_text(file.begin(), file.end());
    const std::size_t data = as_text.find("IDAT") + 4;
    REQUIRE(((file[data + 2] >> 1) & 3) == 2);

    const PngImage image = load("large");
    REQUIRE(image.width == 96);
    REQUIRE(image.height == 80);
    int wrong = 0;
    for (int y = 0; y < 80; ++y)
        for (int x = 0; x < 96; ++x)
            for (int c = 0; c < 3; ++c)
                if (std::abs(image.rgb[(y * 96 + x) * 3 + c] - large_value(x, y, c)) > 1e-6) ++wrong;
    CHECK(wrong == 0);
}

TEST_CASE("PNG: photos are converted to amounts of light", "[png]") {
    const PngImage raw = load("grey8"), light = load("grey8", true);
    // Pixel (5, 0) holds 35 / 255, pixel (12, 8) holds 188 / 255.
    CHECK_THAT(raw.rgb[5 * 3], WithinAbs(35 / 255.0, 1e-6));
    CHECK_THAT(light.rgb[5 * 3], WithinAbs(0.01680738, 1e-6));
    CHECK_THAT(light.rgb[(8 * 13 + 12) * 3], WithinAbs(0.50288646, 1e-6));
    CHECK(light.rgb[0] == 0);
}

TEST_CASE("PNG: the picture repeats and is smoothed between pixels", "[png]") {
    PngImage image;
    image.width = 2;
    image.height = 2;
    image.rgb = {0, 0, 0, 1, 0, 0,    // black, red
                 0, 1, 0, 0, 0, 1};   // green, blue
    // Pixel centers.
    CHECK_THAT(image.at(0.25, 0.25).length(), WithinAbs(0, 1e-12));
    CHECK_THAT(image.at(0.75, 0.25).x, WithinAbs(1, 1e-12));
    CHECK_THAT(image.at(0.25, 0.75).y, WithinAbs(1, 1e-12));
    CHECK_THAT(image.at(0.75, 0.75).z, WithinAbs(1, 1e-12));
    // Half-way between black and red; the middle of the picture mixes the four.
    CHECK_THAT(image.at(0.5, 0.25).x, WithinAbs(0.5, 1e-12));
    const Color middle = image.at(0.5, 0.5);
    CHECK_THAT(middle.x, WithinAbs(0.25, 1e-12));
    CHECK_THAT(middle.y, WithinAbs(0.25, 1e-12));
    CHECK_THAT(middle.z, WithinAbs(0.25, 1e-12));
    // One tile per unit, in both directions, negative positions included; the left edge
    // is smoothed with the right one.
    CHECK_THAT((image.at(3.75, -1.75) - image.at(0.75, 0.25)).length(), WithinAbs(0, 1e-12));
    CHECK_THAT(image.at(0, 0.25).x, WithinAbs(0.5, 1e-12));
    CHECK(image.at(1e300, 0).length() == 0);
}

TEST_CASE("PNG: unreadable files are reported with the reason", "[png][errors]") {
    CHECK_THROWS_WITH(load("missing"), ContainsSubstring("test: cannot open the image 'tests/data/missing.png'"));
    CHECK_THROWS_WITH(load("interlaced"), ContainsSubstring("is not a readable PNG image (interlaced images are not supported"));

    const std::vector<unsigned char> good = bytes_of("rgb8");
    auto reason = [](std::vector<unsigned char> file) {
        try {
            PngImage::decode(file, false);
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string("read");
    };
    CHECK(reason(good) == "read");
    CHECK(reason({'G', 'I', 'F', '8', '9', 'a', 0, 0}) == "missing PNG signature");
    CHECK(reason({good.begin(), good.begin() + 20}) == "the file ends too early");

    std::vector<unsigned char> changed = good;
    changed[24] = 4;  // bits per value
    CHECK_THAT(reason(changed), ContainsSubstring("only 8 or 16 bits per value"));
    changed = good;
    changed[19] = 0;  // width
    CHECK_THAT(reason(changed), ContainsSubstring("image size must be between"));
    changed = good;
    changed[23] = 14;  // height: more rows than there is data for
    CHECK(reason(changed) == "the pixel data does not have the size of the image");

    // Damaged compressed data: found by the checksum, or sooner.
    const std::string as_text(good.begin(), good.end());
    const std::size_t data = as_text.find("IDAT") + 4;
    changed = good;
    changed[data] = 0x79;
    CHECK(reason(changed) == "unknown compression method");
    changed = good;
    changed[data + 12] ^= 0x10;
    CHECK(reason(changed) != "read");

    const unsigned char cut[] = {0x78, 0x9c, 0x01, 0x02, 0x00};
    CHECK_THROWS_WITH(zlib_unpack(cut, sizeof cut), ContainsSubstring("ends too early"));
    const unsigned char plain[] = {0x78, 0x9c, 0x01, 0x01, 0x00, 0xfe, 0xff, 'a', 0, 0x62, 0, 0x62};
    CHECK(zlib_unpack(plain, sizeof plain) == std::vector<unsigned char>{'a'});
    const unsigned char wrong_sum[] = {0x78, 0x9c, 0x01, 0x01, 0x00, 0xfe, 0xff, 'a', 0, 0x62, 0, 0x63};
    CHECK_THROWS_WITH(zlib_unpack(wrong_sum, sizeof wrong_sum), ContainsSubstring("wrong checksum"));
    const unsigned char wrong_length[] = {0x78, 0x9c, 0x01, 0x01, 0x00, 0xfe, 0xfe, 'a', 0, 0x62, 0, 0x62};
    CHECK_THROWS_WITH(zlib_unpack(wrong_length, sizeof wrong_length), ContainsSubstring("damaged block"));
    const unsigned char unknown_block[] = {0x78, 0x9c, 0x07, 0, 0, 0, 0, 0};
    CHECK_THROWS_WITH(zlib_unpack(unknown_block, sizeof unknown_block), ContainsSubstring("unknown kind of block"));
}

// ---- Pictures in the scene file ----

#include "helpers.h"
#include "scene/scene_loader.h"

TEST_CASE("Scene: [image] sections are called in formulas and laid on materials", "[png][scene]") {
    const std::string scene =
        "[image grey]\nfile = grey8.png\nvalues = plain\n"
        "[image photo]\nfile = rgb8.png\n"
        "[function twice]\nargs = u v\nvalue = 2 * grey(u, v)\n"
        "[material wall]\ntype = diffuse\ncolor = 0.5 1 2\nphoto = photo\n"
        "let tile = 2\nphoto_u = x / tile\nphoto_v = z / tile\n"
        "[material plain_wall]\ntype = diffuse\ncolor = 0.5 1 2\ntexture = grey(x, z)\n";
    const Config config = load_text(scene, "tests/data");
    const auto lib = config.shared_library();

    // name(u, v) = brightness at that point: pixel (5, 0) holds 35 / 255.
    CHECK_THAT(lib->constant("grey(5.5 / 13, 0.5 / 9)", "test"), WithinAbs(35 / 255.0, 1e-6));
    CHECK_THAT(lib->constant("twice(5.5 / 13, 0.5 / 9)", "test"), WithinAbs(70 / 255.0, 1e-6));
    // A color picture gives the brightness the eye sees (mostly green).
    const PngImage photo = PngImage::load("tests/data/rgb8.png", "test:", true);
    const Color c = photo.at(5.5 / 13, 0.5 / 9);
    CHECK(c.z > c.y);
    CHECK_THAT(lib->constant("photo(5.5 / 13, 0.5 / 9)", "test"), WithinAbs(0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z, 1e-9));

    // On a material the color of the picture multiplies the color of the material.
    const Material wall = load_material(config.get("material", "wall"), lib);
    const Color seen = wall.color_at({2 * 5.5 / 13, 7, 2 * 0.5 / 9}, *lib->tables());
    CHECK_THAT(seen.x, WithinAbs(0.5 * c.x, 1e-9));
    CHECK_THAT(seen.y, WithinAbs(1 * c.y, 1e-9));
    CHECK_THAT(seen.z, WithinAbs(2 * c.z, 1e-9));
    const Material plain_wall = load_material(config.get("material", "plain_wall"), lib);
    CHECK_THAT(plain_wall.color_at({5.5 / 13, 0, 0.5 / 9}, *lib->tables()).y, WithinAbs(35 / 255.0, 1e-6));

    auto loading = [](const std::string& text) { return [text] { load_text(text, "tests/data"); }; };
    CHECK_THROWS_WITH(loading("[image]\nfile = grey8.png\n")(), ContainsSubstring("an image needs a name"));
    CHECK_THROWS_WITH(loading("[image a]\nfile = nothing.png\n")(), ContainsSubstring("cannot open the image"));
    CHECK_THROWS_WITH(loading("[image a]\nfile = interlaced.png\n")(), ContainsSubstring("interlaced images are not supported"));
    CHECK_THROWS_WITH(loading("[image a]\nfile = grey8.png\nvalues = raw\n")(), ContainsSubstring("'values'"));
    CHECK_THROWS_WITH(loading("[image sin]\nfile = grey8.png\n")(), ContainsSubstring("built-in function name"));
    CHECK_THROWS_WITH(loading("[variables]\na = 1\n[image a]\nfile = grey8.png\n")(), ContainsSubstring("already used"));
    CHECK_THROWS_WITH(lib->constant("grey(1)", "test"), ContainsSubstring("'grey' takes 2 argument(s), got 1"));
    CHECK_THROWS_WITH(load_material(load_text("[material m]\ntype = diffuse\ncolor = 1 1 1\nphoto = nothing\nphoto_u = x\nphoto_v = z\n")
                                        .get("material", "m"),
                                    lib),
                      ContainsSubstring("unknown image 'nothing'"));
}
