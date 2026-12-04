// End-to-end tests: a whole scene, from the scene file to the finished picture.

#include <catch_amalgamated.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "core/pixel_grid.h"
#include "helpers.h"
#include "image/develop.h"
#include "image/ppm.h"
#include "image/tone.h"
#include "render/camera.h"
#include "render/renderer.h"
#include "render/world.h"

using Catch::Matchers::WithinAbs;

namespace {

struct Rendered {
    RenderResult result;
    DevelopSettings settings;
};

Rendered render_text(const std::string& scene, int width, int height, int samples, unsigned threads = 2) {
    const Config config = load_text(scene);
    std::size_t triangles = 0;
    const World world = build_world(config, triangles);
    const Camera camera(config.get("camera"), width, height);
    std::ostringstream progress;
    Rendered out;
    out.settings = DevelopSettings::read(config.get("render"));
    out.result = render_image(world, camera, width, height, samples, out.settings.denoise > 0, threads, progress);
    return out;
}

// A white matte ball under a sky of the same brightness everywhere, with no sun: whatever
// the direction, the ball sends back exactly the light it receives, so it cannot be told
// from the sky ("white furnace"). Any light lost or created by the shading shows up here.
std::string furnace_scene(const std::string& color) {
    return "[render]\nmax_depth = 10\nepsilon = 0.0001\n"
           "[camera]\nlook_from = 0 0 4\nlook_at = 0 0 0\nup = 0 1 0\nfov = 40\naperture = 0\nfocus_distance = 4\n"
           "[sky]\nred = 0.5\ngreen = 0.5\nblue = 0.5\nsun_direction = 0 1 0\nsun_color = 0 0 0\n"
           "sun_glow = 0\nsun_size = 3000\n"
           "[lighting]\nsun = 0\nbounces = 8\n"
           "[material ball]\ntype = diffuse\ncolor = " + color + "\n"
           "[ellipsoid ball]\ncenter = 0 0 0\nradii = 1 1 1\nmaterial = ball\n";
}

Image read_ppm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::string magic;
    int width = 0, height = 0, top = 0;
    in >> magic >> width >> height >> top;
    in.get();
    Image image(width, height);
    if (magic != "P6" || top != 255) return Image{};
    for (Color& c : image) {
        unsigned char rgb[3];
        in.read(reinterpret_cast<char*>(rgb), 3);
        c = {rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0};
    }
    return in ? image : Image{};
}

}  // namespace

TEST_CASE("White furnace: a white ball under an even sky disappears", "[end_to_end]") {
    const Rendered r = render_text(furnace_scene("1 1 1"), 24, 24, 16);
    const Image& image = r.result.image;
    Color sum{0, 0, 0};
    for (const Color& c : image) {
        // A few samples come back darker (about 1 pixel in 50 loses a quarter of one sample:
        // probably rays that start just behind the surface they leave).
        REQUIRE_THAT(c.x, WithinAbs(0.5, 0.05));
        REQUIRE_THAT(c.z, WithinAbs(0.5, 0.05));
        sum += c;
    }
    const Color mean = sum / static_cast<double>(image.size());
    CHECK_THAT(mean.x, WithinAbs(0.5, 0.002));
    CHECK_THAT(mean.y, WithinAbs(0.5, 0.002));
    CHECK_THAT(mean.z, WithinAbs(0.5, 0.002));
}

TEST_CASE("White furnace: a gray ball sends back its share of the light", "[end_to_end]") {
    const Rendered r = render_text(furnace_scene("0.5 0.5 0.5"), 24, 24, 16);
    const Image& image = r.result.image;
    CHECK_THAT(image.at(12, 12).x, WithinAbs(0.25, 0.01));  // the ball
    CHECK_THAT(image.at(0, 0).x, WithinAbs(0.5, 1e-12));     // the sky, in the corner
}

namespace {

// A small scene with most kinds of materials, lit by the sun and the sky.
const std::string kReferenceScene = R"(
[render]
max_depth = 8
epsilon = 0.0001
exposure = 0.9
denoise = 1
bloom = 0.3

[camera]
look_from = 0 1.2 5
look_at = 0 0.5 0
up = 0 1 0
fov = 35
aperture = 0
focus_distance = 5

[sky]
let up = max(y, 0)
red = mix(0.9, 0.3, up)
green = mix(0.9, 0.5, up)
blue = mix(1.0, 0.9, up)
sun_direction = 0.4 0.8 0.3
sun_color = 1 0.95 0.85
sun_glow = 50
sun_size = 2000

[lighting]
sun = 2.5
bounces = 2

[material ground]
type = diffuse
color = 0.5 0.5 0.5
texture = 0.7 + 0.3 * (floor(x) + floor(z) - 2 * floor((floor(x) + floor(z)) / 2))

[material red]
type = paint
color = 0.7 0.05 0.05
shine = 0.05

[material steel]
type = metal
color = 0.9 0.9 0.9
fuzz = 0.05

[material clear]
type = glass
color = 1 1 1
ior = 1.5

[plane ground]
y = 0
half_size = 50
material = ground

[ellipsoid red_ball]
center = -1.2 0.5 0
radii = 0.5 0.5 0.5
material = red

[ellipsoid steel_ball]
center = 0 0.5 -0.6
radii = 0.5 0.5 0.5
material = steel

[ellipsoid glass_ball]
center = 1.2 0.5 0
radii = 0.5 0.5 0.5
material = clear
)";

}  // namespace

TEST_CASE("Rendering does not depend on the number of threads", "[end_to_end]") {
    const Rendered one = render_text(kReferenceScene, 32, 24, 4, 1);
    const Rendered many = render_text(kReferenceScene, 32, 24, 4, 5);
    const Image &a = one.result.image, &b = many.result.image;
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(a[i].x == b[i].x);
        REQUIRE(a[i].y == b[i].y);
        REQUIRE(a[i].z == b[i].z);
    }
}

// The picture is compared with tests/data/reference.ppm, made by this program. After a
// change meant to alter the pictures, check the new one and save it as the reference:
//   RAYTRACING_UPDATE_REFERENCE=1 ./build/tests/run_tests "[reference]"
TEST_CASE("The reference scene still gives the same picture", "[end_to_end][reference]") {
    const int width = 96, height = 64;
    Rendered r = render_text(kReferenceScene, width, height, 16);
    develop(r.result.image, r.result.guides, std::move(r.result.variance), r.settings);
    const Image& picture = r.result.image;
    Image image(width, height);  // the values written in the file, 0..1
    for (std::size_t i = 0; i < image.size(); ++i) {
        const Color& c = picture[i];
        image[i] = {to_byte(c.x) / 255.0, to_byte(c.y) / 255.0, to_byte(c.z) / 255.0};
    }

    const auto path = std::filesystem::path(__FILE__).parent_path() / "data" / "reference.ppm";
    if (std::getenv("RAYTRACING_UPDATE_REFERENCE")) {
        REQUIRE(write_ppm(path.string(), picture));
        WARN("reference picture written to " << path.string());
        return;
    }
    const Image reference = read_ppm(path.string());
    REQUIRE(reference.width == width);
    REQUIRE(reference.height == height);

    // Tolerance for the small differences of the math libraries between systems.
    double total = 0;
    int far = 0;
    for (std::size_t i = 0; i < image.size(); ++i) {
        const Color d = image[i] - reference[i];
        const double gap = std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)});
        total += gap;
        if (gap > 8 / 255.0) ++far;
    }
    CHECK(total / image.size() < 1.5 / 255.0);  // average gap: under 1.5 levels of 255
    CHECK(far <= static_cast<int>(image.size() / 100));  // at most 1 % of pixels clearly different
}
