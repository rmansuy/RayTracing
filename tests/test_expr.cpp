// Formula language (expr.h) and scene file reader (config.h).

#include <catch_amalgamated.hpp>

#include "helpers.h"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;

TEST_CASE("Arithmetic follows the usual precedence", "[expr]") {
    CHECK(eval("1 + 2 * 3") == 7);
    CHECK(eval("(1 + 2) * 3") == 9);
    CHECK(eval("2 ^ 3 ^ 2") == 512);  // power is right-associative
    CHECK(eval("-2 ^ 2") == -4);      // unary minus applies after the power
    CHECK(eval("10 - 4 - 3") == 3);   // left-associative
    CHECK(eval("1e-2 * 100") == 1);
}

TEST_CASE("Comparisons and logic give 1 or 0", "[expr]") {
    CHECK(eval("3 > 2") == 1);
    CHECK(eval("3 < 2") == 0);
    CHECK(eval("1 < 2 and 2 < 3") == 1);
    CHECK(eval("1 > 2 or 0") == 0);
    CHECK(eval("not 0") == 1);
    CHECK(eval("if(2 > 1, 10, 20)") == 10);
}

TEST_CASE("Built-in functions", "[expr]") {
    CHECK_THAT(eval("sin(pi / 2)"), WithinAbs(1, 1e-12));
    CHECK_THAT(eval("rad(180)"), WithinAbs(3.141592653589793, 1e-12));
    CHECK(eval("clamp(5, 0, 1)") == 1);
    CHECK(eval("mix(10, 20, 0.25)") == 12.5);
    CHECK(eval("smoothstep(0, 1, 0.5)") == 0.5);
    CHECK(eval("sq(3)") == 9);
    CHECK(eval("hypot(3, 4)") == 5);
    CHECK(eval("mod(7, 3)") == 1);
    CHECK(eval("mod(-1, 3)") == 2);  // always positive, like a remainder on a circle
    CHECK(eval("spow(-8, 1/3)") == Catch::Approx(-2));
    CHECK(eval("min(3, 1)") == 1);
    CHECK_THROWS_AS(eval("min(3, 1, 2)"), ConfigError);  // two arguments only
}

TEST_CASE("Noise is smooth, bounded and repeatable", "[expr]") {
    const double a = eval("noise(1.3, 2.7, 0.4)");
    CHECK(a == eval("noise(1.3, 2.7, 0.4)"));
    CHECK(a >= -1);
    CHECK(a <= 1);
    CHECK_THAT(eval("noise(1.3001, 2.7, 0.4)"), WithinAbs(a, 0.01));
    CHECK(eval("noise(0, 0, 0)") == 0);  // zero on the lattice points
    const double f = eval("fbm(0.3, 0.7, 1.1)");
    CHECK(f >= -2);
    CHECK(f <= 2);
}

TEST_CASE("Variables, functions and curves of the scene file", "[expr][config]") {
    const std::string scene = R"(
[variables]
a = 2
b = a * 3            # uses an earlier variable

[function twice]
args = x
let y = x * 2
value = y + b - b

[curve ramp]
0 0
1 10
2 10
)";
    CHECK(eval("b", scene) == 6);
    CHECK(eval("twice(a)", scene) == 4);
    CHECK(eval("ramp(0.5)", scene) == Catch::Approx(5).margin(1.5));  // smooth curve through the points
    CHECK(eval("ramp(0)", scene) == Catch::Approx(0).margin(1e-9));
    CHECK(eval("ramp(1)", scene) == Catch::Approx(10).margin(1e-9));
    CHECK(eval("ramp(-5)", scene) == Catch::Approx(0).margin(1e-9));  // flat outside the points
}

TEST_CASE("Formula errors are reported clearly", "[expr]") {
    CHECK_THROWS_WITH(eval("1 +"), ContainsSubstring("test"));
    CHECK_THROWS_AS(eval("unknown_name + 1"), ConfigError);
    CHECK_THROWS_WITH(eval("unknown_name + 1"), ContainsSubstring("unknown_name"));
    CHECK_THROWS_AS(eval("sin(1, 2)"), ConfigError);
    CHECK_THROWS_AS(eval("(1 + 2"), ConfigError);
}

TEST_CASE("Sections, keys and rows are read", "[config]") {
    const Config config = load_text(R"(
# comment line
[camera]
fov = 30            # trailing comment
look_from = 1 2 3
mode = film
smooth = yes

[copies wheels]
1 0 2
-1 0 2 45 mirror
)");
    const Section& cam = config.get("camera");
    CHECK(cam.number("fov") == 30);
    CHECK(cam.integer("fov") == 30);
    CHECK(cam.vec3("look_from").y == 2);
    CHECK(cam.text("mode") == "film");
    CHECK(cam.flag("smooth", false));
    CHECK(cam.flag("missing", true));
    CHECK(cam.number("missing", 4.5) == 4.5);

    const auto copies = config.all("copies");
    REQUIRE(copies.size() == 1);
    CHECK(copies[0]->name == "wheels");
    REQUIRE(copies[0]->row_tokens().size() == 2);
    CHECK(copies[0]->row_tokens()[1].back() == "mirror");
}

TEST_CASE("Mistakes in the scene file name the line", "[config]") {
    CHECK_THROWS_WITH(load_text("[camera]\nfov = 30\nfov = 40\n"), ContainsSubstring(":3"));
    CHECK_THROWS_WITH(load_text("fov = 30\n"), ContainsSubstring("[section]"));
    CHECK_THROWS_WITH(load_text("[camera\n"), ContainsSubstring("missing ']'"));
    CHECK_THROWS_WITH(load_text("[camera]\nfov =\n"), ContainsSubstring("missing value"));

    const Config config = load_text("[camera]\nfov = 30.5\nflag = maybe\n");
    CHECK_THROWS_WITH(config.get("camera").integer("fov"), ContainsSubstring("whole number"));
    CHECK_THROWS_WITH(config.get("camera").flag("flag", false), ContainsSubstring("yes or no"));
    CHECK_THROWS_WITH(config.get("camera").number("nope"), ContainsSubstring("missing key 'nope'"));
    CHECK_THROWS_WITH(config.get("render"), ContainsSubstring("missing section [render]"));
}

TEST_CASE("Unused keys and unknown sections give warnings", "[config]") {
    const Config config = load_text("[camera]\nfov = 30\nfvo = 40\n[camra]\nx = 1\n");
    CHECK(config.get("camera").number("fov") == 30);
    std::ostringstream out;
    config.report_unused(out, {"camera"});
    CHECK_THAT(out.str(), ContainsSubstring("fvo"));
    CHECK_THAT(out.str(), ContainsSubstring("unknown section type"));
    CHECK_THAT(out.str(), !ContainsSubstring("'fov'"));
}
