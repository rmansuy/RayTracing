// Formula language (expr.h) and scene file reader (config.h).

#include <catch_amalgamated.hpp>

#include <cmath>

#include "core/formula.h"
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

TEST_CASE("Random numbers of the formulas depend on whole numbers only", "[expr]") {
    const double a = eval("rand(7, 3)");
    CHECK(a == eval("rand(7.9, 3.2)"));  // the whole numbers are what count
    CHECK(a != eval("rand(8, 3)"));
    CHECK(a != eval("rand(7, 4)"));
    CHECK(eval("rand(-1, 0)") != eval("rand(0, 0)"));
    // Spread evenly over 0..1, and a multiple of 2^-24: single precision holds it exactly.
    int in_bucket[10] = {};
    double sum = 0;
    for (int n = 0; n < 10000; ++n) {
        const double v = expr::random_of(n, 31);
        REQUIRE(v >= 0);
        REQUIRE(v < 1);
        REQUIRE(static_cast<double>(static_cast<float>(v)) == v);
        ++in_bucket[static_cast<int>(v * 10)];
        sum += v;
    }
    CHECK_THAT(sum / 10000, WithinAbs(0.5, 0.01));
    for (const int count : in_bucket) CHECK(std::abs(count - 1000) < 130);
    CHECK(eval("rand(1e12, 0)") == 0);  // too large to be a whole number of the machine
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

TEST_CASE("Every built-in function and comparison", "[expr]") {
    CHECK(eval("abs(-2)") == 2);
    CHECK(eval("sqrt(9)") == 3);
    CHECK(eval("pow(2, 10)") == 1024);
    CHECK_THAT(eval("exp(1)"), WithinAbs(std::exp(1.0), 1e-12));
    CHECK_THAT(eval("log(exp(2))"), WithinAbs(2, 1e-12));
    CHECK_THAT(eval("tan(0.5)"), WithinAbs(std::tan(0.5), 1e-12));
    CHECK_THAT(eval("asin(1)"), WithinAbs(std::asin(1.0), 1e-12));
    CHECK_THAT(eval("acos(0)"), WithinAbs(std::acos(0.0), 1e-12));
    CHECK_THAT(eval("atan(1)"), WithinAbs(std::atan(1.0), 1e-12));
    CHECK_THAT(eval("atan2(1, -1)"), WithinAbs(std::atan2(1.0, -1.0), 1e-12));
    CHECK(eval("ceil(1.2)") == 2);
    CHECK(eval("round(2.5)") == 3);
    CHECK(eval("sign(-3)") == -1);
    CHECK(eval("sign(0)") == 0);
    CHECK(eval("sign(4)") == 1);
    CHECK(eval("2 <= 2") == 1);
    CHECK(eval("1 >= 2") == 0);
    CHECK(eval("3 == 3") == 1);
    CHECK(eval("3 != 3") == 0);
}

TEST_CASE("Definition errors of the scene file", "[expr][config][errors]") {
    CHECK_THROWS_WITH(eval("1", "[variables]\nsin = 2\n"), ContainsSubstring("'sin' is a built-in function name"));
    CHECK_THROWS_WITH(eval("1", "[variables]\na = 1\n[function a]\nvalue = 2\n"),
                      ContainsSubstring("the name 'a' is already used"));
    CHECK_THROWS_WITH(eval("c(1)", "[curve c]\n0 1 2\n1 2\n"), ContainsSubstring("each point of a curve"));
    CHECK_THROWS_WITH(eval("c(1)", "[curve c]\n1 1\n0 2\n"), ContainsSubstring("sorted by increasing position"));
    CHECK_THROWS_WITH(eval("nothing(1)"), ContainsSubstring("unknown function 'nothing'"));
}

TEST_CASE("Values of a section: counts and rows", "[config]") {
    const Config config = load_text("[variables]\nk = 2\n[copies list]\n1 2*k\n3 4\n[camera]\nup = 0 1\n");
    const auto rows = config.get("copies", "list").rows();
    REQUIRE(rows.size() == 2);
    CHECK(rows[0][1] == 4);
    CHECK(rows[1][0] == 3);
    CHECK_THROWS_WITH(config.get("camera").vec3("up"), ContainsSubstring("expects 3 value(s), got 2"));
}

TEST_CASE("Values checked against a range", "[config]") {
    const Config config = load_text("[render]\na = 0.5\nb = -1\nc = 3\nmode = fast\nzero = 0\n");
    const Section& s = config.get("render");
    CHECK(s.between("a", 0, 1, 9) == 0.5);
    CHECK(s.between("missing", 0, 1, 9) == 9);  // the fallback is not checked
    CHECK_THROWS_WITH(s.between("c", 0, 2.5, 0), ContainsSubstring("'c' must be between 0 and 2.5"));
    CHECK(s.positive("a") == 0.5);
    CHECK_THROWS_WITH(s.positive("zero"), ContainsSubstring("'zero' must be positive"));
    CHECK(s.non_negative("zero") == 0);
    CHECK_THROWS_WITH(s.non_negative("b", 1), ContainsSubstring("'b' cannot be negative"));
    CHECK(s.integer_between("c", 1, 3, 0) == 3);
    CHECK_THROWS_WITH(s.integer_between("c", 4, 8, 0), ContainsSubstring("'c' must be between 4 and 8"));
    CHECK(s.choice("mode", {"fast", "slow"}, "slow") == "fast");
    CHECK(s.choice("other", {"fast", "slow"}, "slow") == "slow");
    CHECK_THROWS_WITH(s.choice("mode", {"low", "medium", "high"}, "low"),
                      ContainsSubstring("'mode' must be low, medium or high"));
    CHECK_THROWS_WITH(s.fail("a", "is wrong"), ContainsSubstring("[render]") && ContainsSubstring("'a' is wrong"));
}

// ---- Functions are copied into the programs that call them ----

TEST_CASE("Functions calling functions give the same values once copied in", "[expr][inline]") {
    const std::string scene = R"(
[variables]
k = 3

[function twice]
args = x
let y = x * 2
value = y

[function hyp]            # its own "let" values, and two calls of another function
args = a b
let a2 = a * a
let b2 = twice(b) * b / 2
value = sqrt(a2 + b2)

[function mix3]           # the same function called in its own arguments
args = a b c
let m = hyp(a, b)
let n = hyp(hyp(a, b), c)
value = m * 100 + n + k

[curve ramp]
0 0
1 10
)";
    CHECK(eval("twice(twice(twice(1)))", scene) == 8);
    CHECK(eval("twice(1) + twice(10) * twice(100)", scene) == 2 + 20 * 200);
    CHECK(eval("hyp(3, 4)", scene) == 5);
    CHECK(eval("hyp(hyp(3, 4), 12)", scene) == 13);
    // The values of an inner call must not disturb those of the call around it.
    CHECK(eval("mix3(3, 4, 12)", scene) == 5 * 100 + 13 + 3);
    CHECK(eval("mix3(twice(1.5), twice(2), hyp(twice(2.5), 12) - 1)", scene) == 5 * 100 + 13 + 3);
    CHECK(eval("hyp(mix3(3, 4, 12) - 513, twice(2))", scene) == 5);
    CHECK(eval("twice(ramp(0)) + ramp(twice(0.5))", scene) == Catch::Approx(10).margin(1e-9));
}

TEST_CASE("One program computes several values sharing their let lines", "[expr][inline]") {
    const Config config = load_text("[function half]\nargs = x\nlet h = x / 2\nvalue = h\n"
                                    "[thing]\nlet r = sqrt(x * x + y * y)\nlet d = half(r) * 2\n");
    const expr::Library& lib = config.library();
    const auto lets = config.sections().back().lets();
    const expr::Procedure p = lib.procedure({"x", "y"}, lets, {{"", "r + 1", "test"}, {"", "d * 10 + half(x)", "test"}, {"", "y", "test"}});
    REQUIRE(p);
    CHECK(p.results == 4);  // after x, y, r and d
    CHECK(p.program.slots >= 7);
    CHECK(p.program.slots <= expr::kMaxSlots);
    double slots[expr::kMaxSlots];
    slots[0] = 3;
    slots[1] = 4;
    expr::run(p.program, *lib.tables(), slots);
    CHECK(slots[2] == 5);
    CHECK(slots[p.results] == 6);
    CHECK(slots[p.results + 1] == 51.5);
    CHECK(slots[p.results + 2] == 4);
    CHECK_FALSE(expr::Procedure{});

    // A program is a plain list: it never grows a stack deeper than announced.
    CHECK(p.program.stack >= 2);
    CHECK(p.program.stack <= expr::kMaxStack);
    CHECK_THROWS_WITH(lib.procedure({"x"}, {{"x", "1", "here"}}, {}), ContainsSubstring("'x' is already defined"));
}

TEST_CASE("Programs that would need too much room are refused", "[expr][inline][errors]") {
    // Each function keeps 3 values and calls the next one: 100 of them need 300 slots.
    std::string chain = "[function f0]\nargs = x\nlet a = x + 1\nlet b = a + 1\nvalue = b\n";
    for (int i = 1; i < 100; ++i) {
        const std::string n = std::to_string(i), before = std::to_string(i - 1);
        chain += "[function f" + n + "]\nargs = x\nlet a = x + 1\nlet b = f" + before + "(a)\nvalue = b\n";
    }
    CHECK(eval("f50(0)", chain) == 2 + 50);
    CHECK_THROWS_WITH(eval("f99(0)", chain), ContainsSubstring("too many values (max 256)"));

    // Values waiting on the stack while calls nest inside one another.
    std::string deep = "1";
    for (int i = 0; i < 70; ++i) deep = "1 + (" + deep + ")";
    CHECK_THROWS_WITH(eval(deep), ContainsSubstring("expression too complex"));
    const std::string adder = "[function add]\nargs = a b\nvalue = a + b\n";
    std::string nested = "1";
    for (int i = 0; i < 40; ++i) nested = "add(1, " + nested + ")";
    CHECK(eval(nested, adder) == 41);
    for (int i = 0; i < 40; ++i) nested = "add(1, " + nested + ")";
    CHECK_THROWS_WITH(eval(nested, adder), ContainsSubstring("expression too complex"));
}
