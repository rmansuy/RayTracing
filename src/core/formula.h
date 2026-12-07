#pragma once

// The small machine that computes the formulas of the scene file, and the tables it
// reads (curves, pictures). Formulas are compiled by scene/expr.h; what is left here is
// plain data and one loop, with nothing that calls itself.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

#include "core/picture.h"

namespace expr {

constexpr int kMaxStack = 64;  // max depth of an expression
constexpr int kMaxSlots = 256; // max values a program keeps (parameters, "let" values, those of the functions it calls)

enum class Op : unsigned char {
    Const, Load, Store, Add, Sub, Mul, Div, Pow, Neg, Not, Lt, Gt, Le, Ge, Eq, Ne, And, Or, Builtin, Curve, Image
};

struct Instr {
    Op op;
    int a = 0;     // slot, builtin, curve or function index
    double k = 0;  // constant
};

// A list of instructions for a small stack machine, run from the first to the last:
// no jumps, no calls (the functions of the scene file are copied in where they are used).
// It reads and writes a table of values, the "slots".
struct Program {
    std::vector<Instr> code;
    int slots = 0;  // size of the table of values it needs
    int stack = 0;  // most values it holds at once on the stack
};

// A program that computes several values at once: given its parameters in the first
// slots, it leaves its results in the slots results, results + 1...
struct Procedure {
    Program program;
    int results = 0;

    explicit operator bool() const { return !program.code.empty(); }
};

using Curve = std::vector<std::pair<double, double>>;  // (position, value), positions ascending

// Smooth curve through the control points (cubic Hermite / Catmull-Rom).
inline double spline(const Curve& p, double x) {
    const int n = static_cast<int>(p.size());
    if (x <= p.front().first) return p.front().second;
    if (x >= p.back().first) return p.back().second;
    int i = 0;
    while (x > p[i + 1].first) ++i;
    auto slope = [&](int k) {
        const int a = std::max(k - 1, 0), b = std::min(k + 1, n - 1);
        return (p[b].second - p[a].second) / (p[b].first - p[a].first);
    };
    const double h = p[i + 1].first - p[i].first, t = (x - p[i].first) / h;
    const double t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * p[i].second + (t3 - 2 * t2 + t) * h * slope(i) +
           (-2 * t3 + 3 * t2) * p[i + 1].second + (t3 - t2) * h * slope(i + 1);
}

struct BuiltinInfo {
    const char* name;
    int args;
    const char* help;
};

inline constexpr BuiltinInfo kBuiltins[] = {
    {"abs", 1, "absolute value"},
    {"sqrt", 1, "square root"},
    {"sq", 1, "square: sq(a) = a * a"},
    {"pow", 2, "power: pow(a, b) = a ^ b"},
    {"exp", 1, "exponential"},
    {"log", 1, "natural logarithm"},
    {"sin", 1, "sine (radians)"},
    {"cos", 1, "cosine (radians)"},
    {"tan", 1, "tangent (radians)"},
    {"asin", 1, "arc sine"},
    {"acos", 1, "arc cosine"},
    {"atan", 1, "arc tangent"},
    {"atan2", 2, "angle of the point (x, y): atan2(y, x)"},
    {"hypot", 2, "length: hypot(a, b) = sqrt(a*a + b*b)"},
    {"min", 2, "smaller value"},
    {"max", 2, "larger value"},
    {"clamp", 3, "clamp(v, lo, hi): v limited to lo..hi"},
    {"floor", 1, "round down"},
    {"ceil", 1, "round up"},
    {"round", 1, "round to nearest"},
    {"sign", 1, "-1, 0 or 1"},
    {"spow", 2, "signed power: sign(a) * |a| ^ b"},
    {"smoothstep", 3, "smoothstep(a, b, x): 0 before a, 1 after b, smooth in between"},
    {"mix", 3, "mix(a, b, t) = a + (b - a) * t"},
    {"if", 3, "if(condition, value if true, value if false)"},
    {"mod", 2, "mod(a, b): remainder of a / b, always between 0 and b"},
    {"rad", 1, "degrees to radians"},
    {"noise", 3, "smooth random value in -1..1 at the point (x, y, z)"},
    {"fbm", 3, "cloud-like noise in about -1..1: several layers of noise(x, y, z)"},
    {"rand", 2, "rand(n, seed): random number in 0..1 for the whole number n, always the same one"},
};

enum BuiltinId {
    kAbs, kSqrt, kSq, kPow, kExp, kLog, kSin, kCos, kTan, kAsin, kAcos, kAtan, kAtan2, kHypot,
    kMin, kMax, kClamp, kFloor, kCeil, kRound, kSign, kSpow, kSmoothstep, kMix, kIf, kMod, kRad, kNoise, kFbm, kRand
};

// Gradient ("Perlin") noise: smooth, repeatable pseudo-random values in -1..1.
inline std::uint32_t lattice_hash(std::int32_t x, std::int32_t y, std::int32_t z) {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 0x8da6b343u ^ static_cast<std::uint32_t>(y) * 0xd8163841u ^
                      static_cast<std::uint32_t>(z) * 0xcb1ab31fu;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return h;
}

// A random number in 0..1 for the whole numbers n and seed (rounded down), always the
// same one. Integers only, and 24 bits: the graphics processor, which computes in single
// precision, gets exactly the same numbers.
inline std::uint32_t mix_bits(std::uint32_t v) {  // PCG hash (www.pcg-random.org)
    const std::uint32_t state = v * 747796405u + 2891336453u;
    const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
inline double random_of(double n, double seed) {
    if (!(std::fabs(n) < 1e9 && std::fabs(seed) < 1e9)) return 0;  // also rejects NaN
    const auto whole = static_cast<std::uint32_t>(static_cast<std::int32_t>(std::floor(n)));
    const auto salt = static_cast<std::uint32_t>(static_cast<std::int32_t>(std::floor(seed)));
    return (mix_bits(whole ^ mix_bits(salt + 0x9e3779b9u)) >> 8) * (1.0 / 16777216.0);
}

inline double lattice_gradient(std::uint32_t h, double x, double y, double z) {
    h &= 15;  // one of 12 directions (edges of a cube)
    const double u = h < 8 ? x : y;
    const double v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

inline double noise3(double x, double y, double z) {
    if (!(std::fabs(x) < 1e9 && std::fabs(y) < 1e9 && std::fabs(z) < 1e9)) return 0;  // also rejects NaN
    const double fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
    const auto ix = static_cast<std::int32_t>(fx), iy = static_cast<std::int32_t>(fy), iz = static_cast<std::int32_t>(fz);
    x -= fx;
    y -= fy;
    z -= fz;
    auto fade = [](double t) { return t * t * t * (t * (t * 6 - 15) + 10); };
    auto lerp = [](double a, double b, double t) { return a + (b - a) * t; };
    auto corner = [&](int dx, int dy, int dz) {
        return lattice_gradient(lattice_hash(ix + dx, iy + dy, iz + dz), x - dx, y - dy, z - dz);
    };
    const double u = fade(x), v = fade(y), w = fade(z);
    return lerp(lerp(lerp(corner(0, 0, 0), corner(1, 0, 0), u), lerp(corner(0, 1, 0), corner(1, 1, 0), u), v),
                lerp(lerp(corner(0, 0, 1), corner(1, 0, 1), u), lerp(corner(0, 1, 1), corner(1, 1, 1), u), v), w);
}

inline double fbm3(double x, double y, double z) {
    double sum = 0, amplitude = 0.5;
    for (int octave = 0; octave < 5; ++octave) {
        sum += amplitude * noise3(x, y, z);
        x = x * 2 + 17.3;
        y = y * 2 + 5.1;
        z = z * 2 + 9.7;
        amplitude *= 0.5;
    }
    return sum / 0.96875;
}

inline double call_builtin(int id, const double* a) {
    switch (id) {
        case kAbs: return std::fabs(a[0]);
        case kSqrt: return std::sqrt(a[0]);
        case kSq: return a[0] * a[0];
        case kPow: return std::pow(a[0], a[1]);
        case kExp: return std::exp(a[0]);
        case kLog: return std::log(a[0]);
        case kSin: return std::sin(a[0]);
        case kCos: return std::cos(a[0]);
        case kTan: return std::tan(a[0]);
        case kAsin: return std::asin(a[0]);
        case kAcos: return std::acos(a[0]);
        case kAtan: return std::atan(a[0]);
        case kAtan2: return std::atan2(a[0], a[1]);
        case kHypot: return std::hypot(a[0], a[1]);
        case kMin: return std::min(a[0], a[1]);
        case kMax: return std::max(a[0], a[1]);
        case kClamp: return std::clamp(a[0], a[1], a[2]);
        case kFloor: return std::floor(a[0]);
        case kCeil: return std::ceil(a[0]);
        case kRound: return std::round(a[0]);
        case kSign: return a[0] > 0 ? 1.0 : (a[0] < 0 ? -1.0 : 0.0);
        case kSpow: return std::copysign(std::pow(std::fabs(a[0]), a[1]), a[0]);
        case kSmoothstep: {
            const double t = std::clamp((a[2] - a[0]) / (a[1] - a[0]), 0.0, 1.0);
            return t * t * (3 - 2 * t);
        }
        case kMix: return a[0] + (a[1] - a[0]) * a[2];
        case kIf: return a[0] != 0 ? a[1] : a[2];
        case kMod: return a[0] - a[1] * std::floor(a[0] / a[1]);
        case kRad: return a[0] * (std::numbers::pi / 180.0);
        case kNoise: return noise3(a[0], a[1], a[2]);
        case kFbm: return fbm3(a[0], a[1], a[2]);
        case kRand: return random_of(a[0], a[1]);
    }
    return 0;
}

// What the programs can look up: the [curve] and [image] sections, by their number.
struct Tables {
    std::vector<Curve> curves;
    std::vector<Picture> images;
};

// Runs the program on its table of values `slots` (at least `p.slots` of them, the
// first ones holding the parameters). Returns the value left on the stack, if any.
inline double run(const Program& p, const Tables& tables, double* slots) {
    double st[kMaxStack];
    int sp = 0;
    for (const Instr& in : p.code) {
        switch (in.op) {
            case Op::Const: st[sp++] = in.k; break;
            case Op::Load: st[sp++] = slots[in.a]; break;
            case Op::Store: slots[in.a] = st[--sp]; break;
            case Op::Add: --sp; st[sp - 1] += st[sp]; break;
            case Op::Sub: --sp; st[sp - 1] -= st[sp]; break;
            case Op::Mul: --sp; st[sp - 1] *= st[sp]; break;
            case Op::Div: --sp; st[sp - 1] /= st[sp]; break;
            case Op::Pow: --sp; st[sp - 1] = std::pow(st[sp - 1], st[sp]); break;
            case Op::Neg: st[sp - 1] = -st[sp - 1]; break;
            case Op::Not: st[sp - 1] = st[sp - 1] == 0 ? 1.0 : 0.0; break;
            case Op::Lt: --sp; st[sp - 1] = st[sp - 1] < st[sp] ? 1.0 : 0.0; break;
            case Op::Gt: --sp; st[sp - 1] = st[sp - 1] > st[sp] ? 1.0 : 0.0; break;
            case Op::Le: --sp; st[sp - 1] = st[sp - 1] <= st[sp] ? 1.0 : 0.0; break;
            case Op::Ge: --sp; st[sp - 1] = st[sp - 1] >= st[sp] ? 1.0 : 0.0; break;
            case Op::Eq: --sp; st[sp - 1] = st[sp - 1] == st[sp] ? 1.0 : 0.0; break;
            case Op::Ne: --sp; st[sp - 1] = st[sp - 1] != st[sp] ? 1.0 : 0.0; break;
            case Op::And: --sp; st[sp - 1] = (st[sp - 1] != 0 && st[sp] != 0) ? 1.0 : 0.0; break;
            case Op::Or: --sp; st[sp - 1] = (st[sp - 1] != 0 || st[sp] != 0) ? 1.0 : 0.0; break;
            case Op::Builtin: {
                sp -= kBuiltins[in.a].args;
                const double v = call_builtin(in.a, st + sp);
                st[sp++] = v;
                break;
            }
            case Op::Curve: st[sp - 1] = spline(tables.curves[in.a], st[sp - 1]); break;
            case Op::Image: {
                sp -= 1;
                const Color c = tables.images[in.a].at(st[sp - 1], st[sp]);
                st[sp - 1] = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;  // brightness
                break;
            }
        }
    }
    return sp > 0 ? st[0] : 0;
}

}  // namespace expr
