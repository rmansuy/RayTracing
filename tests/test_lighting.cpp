// Lighting helpers of the renderer: random sampling, Fresnel, lamps, fog, image effects.

#include <catch_amalgamated.hpp>

#include "core/math.h"
#include "core/sampling.h"
#include "image/denoise.h"
#include "image/filters.h"
#include "image/lens.h"
#include "image/tone.h"
#include "render/fog.h"
#include "render/lights.h"
#include "render/optics.h"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("Random directions over a surface stay above it", "[sampling]") {
    Rng rng(1);
    const Vec3 n = unit_vector({0.3, 1, -0.2});
    double mean_cos = 0;
    const int count = 20000;
    for (int i = 0; i < count; ++i) {
        const Vec3 d = random_matte_direction(n, rng);
        REQUIRE(dot(d, n) >= 0);
        mean_cos += dot(unit_vector(d), n);
    }
    // Cosine-weighted directions: the average cosine is 2/3.
    CHECK_THAT(mean_cos / count, WithinAbs(2.0 / 3.0, 0.01));
}

TEST_CASE("Unit disc and sphere samples stay inside", "[sampling]") {
    Rng rng(2);
    for (int i = 0; i < 5000; ++i) {
        double x, y;
        random_in_unit_disc(rng, x, y);
        REQUIRE(x * x + y * y <= 1);
        REQUIRE(random_in_unit_sphere(rng).length_squared() < 1);
        const double r = random_double(rng);
        REQUIRE(r >= 0);
        REQUIRE(r < 1);
    }
}

TEST_CASE("The basis around a direction is orthonormal", "[sampling]") {
    for (const Vec3& n : {Vec3{0, 1, 0}, Vec3{1, 0, 0}, unit_vector({0.2, -0.7, 0.4})}) {
        Vec3 a, b;
        make_basis(n, a, b);
        CHECK_THAT(a.length(), WithinAbs(1, 1e-12));
        CHECK_THAT(b.length(), WithinAbs(1, 1e-12));
        CHECK_THAT(dot(a, n), WithinAbs(0, 1e-12));
        CHECK_THAT(dot(b, n), WithinAbs(0, 1e-12));
        CHECK_THAT(dot(a, b), WithinAbs(0, 1e-12));
    }
}

TEST_CASE("Fresnel reflectance of glass", "[optics]") {
    CHECK_THAT(reflectance(1.0, 1 / 1.5), WithinAbs(0.04, 1e-12));  // 4 % face-on
    CHECK_THAT(reflectance(0.0, 1 / 1.5), WithinAbs(1.0, 1e-12));   // everything at grazing angles
    CHECK(reflectance(0.5, 1 / 1.5) > reflectance(0.9, 1 / 1.5));
}

TEST_CASE("Reflection and refraction directions", "[optics]") {
    const Vec3 n{0, 1, 0};
    const Vec3 in = unit_vector({1, -1, 0});
    const Vec3 r = reflect(in, n);
    CHECK_THAT(r.x, WithinAbs(in.x, 1e-12));
    CHECK_THAT(r.y, WithinAbs(-in.y, 1e-12));
    // Snell: sin(out) = sin(in) / 1.5 when entering glass.
    const Vec3 t = unit_vector(refract(in, n, 1 / 1.5));
    CHECK_THAT(t.x, WithinAbs(in.x / 1.5, 1e-9));
    CHECK(t.y < 0);
}

TEST_CASE("Spotlight beam and low-beam cut-off", "[lamps]") {
    Lamp lamp;
    lamp.spot = true;
    lamp.direction = {1, 0, 0};
    lamp.cos_inner = std::cos(20 * kPi / 180);
    lamp.cos_outer = std::cos(30 * kPi / 180);
    CHECK(lamp.beam({1, 0, 0}) == 1);
    CHECK(lamp.beam(unit_vector({1, 0, 1})) == 0);  // 45 degrees: outside the cone
    const double edge = lamp.beam(unit_vector({std::cos(25 * kPi / 180), 0, std::sin(25 * kPi / 180)}));
    CHECK(edge > 0);
    CHECK(edge < 1);

    lamp.cut = true;  // nothing above 1 degree below the horizontal, soft over +-0.5 degree
    lamp.cut_low = std::sin(-1.5 * kPi / 180);
    lamp.cut_high = std::sin(-0.5 * kPi / 180);
    CHECK(lamp.beam(unit_vector({1, 0.05, 0})) == 0);   // above the cut
    CHECK(lamp.beam(unit_vector({1, -0.1, 0})) == 1);   // well below
    const double soft = lamp.beam({std::cos(kPi / 180), -std::sin(kPi / 180), 0});
    CHECK_THAT(soft, WithinAbs(0.5, 1e-3));            // halfway through the soft edge (measured on sines)
}

TEST_CASE("Fog: closed formula matches a numerical integration", "[fog]") {
    Fog fog;
    fog.on = true;
    fog.density = 0.02;
    fog.height = 4;
    fog.base = 0.3;
    fog.range = 1000;

    for (const Vec3& raw : {Vec3{1, 0.1, 0}, Vec3{1, -0.02, 0.3}, Vec3{0, 1, 0}, Vec3{1, 0, 0}}) {
        const Vec3 dir = unit_vector(raw);
        const Point3 from{0, 0.5, 0};
        const double length = 50, step = 0.001;
        double numeric = 0;
        for (double s = step / 2; s < length; s += step) numeric += fog.density_at((from + s * dir).y) * step;
        CHECK_THAT(fog.optical_depth(from, dir, length), WithinRel(numeric, 1e-6));
    }
    // Uniform fog: Beer-Lambert law.
    fog.height = 0;
    CHECK_THAT(fog.transmittance({0, 0, 0}, {1, 0, 0}, 10), WithinAbs(std::exp(-0.2), 1e-12));
    // Never more than `range` meters of fog.
    CHECK(fog.optical_depth({0, 0, 0}, {1, 0, 0}, kInfinity) == fog.density * fog.range);
}

TEST_CASE("Fog phase function integrates to one", "[fog]") {
    for (double g : {0.0, 0.5, 0.75, -0.3}) {
        Fog fog;
        fog.anisotropy = g;
        const int steps = 20000;
        double total = 0;
        for (int i = 0; i < steps; ++i) {
            const double c = -1 + (i + 0.5) * 2.0 / steps;  // integral over the sphere = 2 pi * integral over cos
            total += fog.phase(c) * 2 * kPi * (2.0 / steps);
        }
        CHECK_THAT(total, WithinAbs(1, 1e-4));
    }
}

TEST_CASE("Image filters", "[image]") {
    const int w = 41, h = 31;
    PixelGrid<double> dot_image(w, h, 0.0);
    dot_image.at(20, 15) = 1;
    gaussian_blur(dot_image, 3.0);
    double sum = 0;
    for (double v : dot_image) sum += v;
    CHECK_THAT(sum, WithinAbs(1, 1e-9));  // blurring keeps the energy (away from the borders)
    CHECK(dot_image.at(20, 15) > dot_image.at(23, 15));

    Image flat(w, h, Color{0.5, 0.5, 0.5});
    vignette(flat, 0.5);
    CHECK_THAT(flat.at(20, 15).x, WithinAbs(0.5, 1e-12));  // the center is untouched
    CHECK(flat[0].x < 0.3);                                // the corners are darker

    double previous = -1;
    for (double c = 0; c <= 20; c += 0.01) {
        const double f = filmic(c);
        REQUIRE(f >= previous);
        REQUIRE(f <= 1);
        previous = f;
    }
    CHECK(filmic(0) == 0);
}

TEST_CASE("The denoiser leaves an even surface unchanged", "[image][denoise]") {
    const int w = 32, h = 24;
    Image image(w, h, Color{0.2, 0.3, 0.4});
    PixelGrid<Guide> guides(w, h, Guide{true, {0.5, 0.5, 0.5}, {0, 1, 0}, {0, 0, 0}, 5.0});
    for (int i = 0; i < w * h; ++i) guides[i].position = {i % w * 0.01, 0, i / w * 0.01};
    denoise(image, guides, PixelGrid<double>(w, h, 0.001), 1.0, 5);
    for (const Color& c : image) {
        REQUIRE_THAT(c.x, WithinAbs(0.2, 1e-9));
        REQUIRE_THAT(c.z, WithinAbs(0.4, 1e-9));
    }
}

TEST_CASE("The denoiser tames isolated bright dots on noisy pixels", "[image][denoise]") {
    const int w = 16, h = 16;
    Image image(w, h, Color{0.2, 0.2, 0.2});
    image.at(8, 8) = {20, 20, 20};
    PixelGrid<Guide> guides(w, h, Guide{true, {0.5, 0.5, 0.5}, {0, 1, 0}, {0, 0, 0}, 5.0});
    PixelGrid<double> variance(w, h, 0.0001);
    variance.at(8, 8) = 100;  // a dot that some lucky samples made very bright
    denoise(image, guides, variance, 1.0, 3);
    CHECK(image.at(8, 8).x < 1);
}

TEST_CASE("The random number generator is the published PCG32", "[sampling][rng]") {
    // First numbers of the reference program of pcg-random.org (seed 42, stream 54).
    Rng rng(42, 54);
    const std::uint32_t expected[] = {0xa15c02b7u, 0x7b47f409u, 0xba1d3330u, 0x83d2f293u, 0xbfa4784bu, 0xcbed606eu};
    for (const std::uint32_t value : expected) CHECK(rng() == value);

    // The same seed and stream give the same numbers; another stream, others.
    Rng a(7, 3), b(7, 3), other_stream(7, 4), other_seed(8, 3);
    CHECK(a == b);
    int same_stream = 0, same_seed = 0;
    for (int i = 0; i < 1000; ++i) {
        const std::uint32_t value = a();
        REQUIRE(b() == value);
        if (other_stream() == value) ++same_stream;
        if (other_seed() == value) ++same_seed;
    }
    CHECK(same_stream == 0);
    CHECK(same_seed == 0);
    CHECK_FALSE(a == other_stream);
}

TEST_CASE("Random numbers are spread evenly, also across neighbouring streams", "[sampling][rng]") {
    // The first number of each of many streams, as the samples of a picture use them.
    const int buckets = 16, count = 160000;
    int in_bucket[16] = {};
    double sum = 0, sum_products = 0, previous = 0.5;
    for (int i = 0; i < count; ++i) {
        Rng rng(static_cast<std::uint64_t>(i % 16), static_cast<std::uint64_t>(i / 16));
        const double v = random_double(rng);
        REQUIRE(v >= 0);
        REQUIRE(v < 1);
        ++in_bucket[static_cast<int>(v * buckets)];
        sum += v;
        sum_products += (v - 0.5) * (previous - 0.5);
        previous = v;
    }
    CHECK_THAT(sum / count, WithinAbs(0.5, 0.004));
    for (const int n : in_bucket) CHECK(std::abs(n - count / buckets) < 400);  // about 4 standard deviations
    // A number tells nothing about the one of the next stream (covariance near 0).
    CHECK_THAT(sum_products / count, WithinAbs(0, 0.001));
}
