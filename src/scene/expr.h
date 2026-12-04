#pragma once

// Small expression language used by the scene file.
//
//   numbers      1.5   -2   3e-2   pi
//   operators    + - * / ^   < <= > >= == !=   and or not   ( )
//   names        parameters (x, y, z, u, v...), "let" values, [variables]
//   calls        built-in functions (see kBuiltins), [function] sections,
//                and [curve] sections (called with one argument: the position)
//   loop values  the variable of a "repeat = name count" line (0, 1, 2...)
//
// Comparisons and logic give 1 (true) or 0 (false). Expressions are compiled once
// into a compact list of instructions, then evaluated quickly many times.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

namespace expr {

constexpr int kMaxStack = 64;  // max depth of an expression
constexpr int kMaxSlots = 64;  // max parameters + "let" values in one block

enum class Op : unsigned char {
    Const, Load, Add, Sub, Mul, Div, Pow, Neg, Not, Lt, Gt, Le, Ge, Eq, Ne, And, Or, Builtin, Curve, Call
};

struct Instr {
    Op op;
    int a = 0;     // slot, builtin, curve or function index
    double k = 0;  // constant
};

struct Program {
    std::vector<Instr> code;
};

// A named value computed from an expression ("let name = expression").
struct Let {
    std::string name, text, where;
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
};

enum BuiltinId {
    kAbs, kSqrt, kSq, kPow, kExp, kLog, kSin, kCos, kTan, kAsin, kAcos, kAtan, kAtan2, kHypot,
    kMin, kMax, kClamp, kFloor, kCeil, kRound, kSign, kSpow, kSmoothstep, kMix, kIf, kMod, kRad, kNoise, kFbm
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
    }
    return 0;
}

class Parser;

// Holds everything expressions can refer to: variables, curves and functions.
// Definitions are compiled on first use, which also detects definitions that
// depend on themselves.
class Library {
public:
    // Parameters followed by "let" values; evaluated into an array of slots.
    struct Block {
        std::vector<std::string> names;
        std::vector<Program> lets;
        std::size_t params = 0;
    };

    void define_variable(const std::string& name, std::string text, std::string where) {
        check_new_name(name, where);
        VariableDef v;
        v.text = std::move(text);
        v.where = std::move(where);
        variables_[name] = std::move(v);
    }

    void define_curve(const std::string& name, std::vector<std::vector<std::string>> rows, std::string where) {
        check_new_name(name, where);
        curve_index_[name] = static_cast<int>(curves_.size());
        CurveDef c;
        c.name = name;
        c.rows = std::move(rows);
        c.where = std::move(where);
        curves_.push_back(std::move(c));
    }

    void define_function(const std::string& name, std::vector<std::string> params, std::vector<Let> lets,
                         std::string value, std::string where) {
        check_new_name(name, where);
        function_index_[name] = static_cast<int>(functions_.size());
        FunctionDef f;
        f.name = name;
        f.params = std::move(params);
        f.lets = std::move(lets);
        f.value_text = std::move(value);
        f.where = std::move(where);
        functions_.push_back(std::move(f));
    }

    // Loop variable of a "repeat" line. It is visible to the expressions compiled while it
    // is set, but not inside functions, curves or regions (pass it to them as an argument).
    void set_loop_variable(const std::string& name, double value, const std::string& where) const {
        if (!loop_variables_.count(name)) check_new_name(name, where);
        loop_variables_[name] = value;
    }
    void clear_loop_variable(const std::string& name) const { loop_variables_.erase(name); }

    // Runs `work` with the loop variables hidden.
    template <class Work>
    auto without_loop_variables(Work&& work) const {
        struct Guard {
            int& counter;
            explicit Guard(int& c) : counter(c) { ++counter; }
            ~Guard() { --counter; }
        } guard(loops_hidden_);
        return work();
    }

    // Compiles `text`; the names in `scope` refer to slots 0, 1, 2...
    Program compile(const std::string& text, const std::vector<std::string>& scope, const std::string& where) const;

    Block make_block(const std::vector<std::string>& params, const std::vector<Let>& lets) const {
        Block b;
        b.names = params;
        b.params = params.size();
        for (const Let& let : lets) {
            for (const auto& n : b.names)
                if (n == let.name) throw ConfigError(let.where + ": '" + let.name + "' is already defined");
            b.lets.push_back(compile(let.text, b.names, let.where));
            b.names.push_back(let.name);
        }
        if (b.names.size() > static_cast<std::size_t>(kMaxSlots))
            throw ConfigError((lets.empty() ? std::string("block") : lets.back().where) + ": too many values (max " +
                              std::to_string(kMaxSlots) + ")");
        return b;
    }

    // Fills the "let" slots; the parameter slots must already be set.
    void run_block(const Block& b, double* slots) const {
        for (std::size_t i = 0; i < b.lets.size(); ++i) slots[b.params + i] = run(b.lets[i], slots);
    }

    double run(const Program& p, const double* slots) const {
        double st[kMaxStack];
        int sp = 0;
        for (const Instr& in : p.code) {
            switch (in.op) {
                case Op::Const: st[sp++] = in.k; break;
                case Op::Load: st[sp++] = slots[in.a]; break;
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
                case Op::Curve: st[sp - 1] = spline(curves_[in.a].curve, st[sp - 1]); break;
                case Op::Call: {
                    const FunctionDef& f = functions_[in.a];
                    const int n = static_cast<int>(f.block.params);
                    sp -= n;
                    double local[kMaxSlots];
                    std::copy(st + sp, st + sp + n, local);
                    run_block(f.block, local);
                    st[sp++] = run(f.value, local);
                    break;
                }
            }
        }
        return st[0];
    }

    // Value of an expression that uses no parameter (numbers in the scene file).
    double constant(const std::string& text, const std::string& where) const {
        return run(compile(text, {}, where), nullptr);
    }

private:
    friend class Parser;

    struct VariableDef {
        std::string text, where;
        int state = 0;  // 0 = not computed, 1 = computing, 2 = done
        double value = 0;
    };
    struct CurveDef {
        std::string name;
        std::vector<std::vector<std::string>> rows;
        std::string where;
        int state = 0;
        Curve curve;
    };
    struct FunctionDef {
        std::string name;
        std::vector<std::string> params;
        std::vector<Let> lets;
        std::string value_text, where;
        int state = 0;
        Block block;
        Program value;
    };

    void check_new_name(const std::string& name, const std::string& where) const {
        if (variables_.count(name) || curve_index_.count(name) || function_index_.count(name) ||
            loop_variables_.count(name))
            throw ConfigError(where + ": the name '" + name + "' is already used");
        for (const auto& b : kBuiltins)
            if (name == b.name) throw ConfigError(where + ": '" + name + "' is a built-in function name");
        if (name == "pi") throw ConfigError(where + ": 'pi' is a reserved name");
    }

    const double* loop_variable(const std::string& name) const {
        if (loops_hidden_ > 0) return nullptr;
        const auto it = loop_variables_.find(name);
        return it == loop_variables_.end() ? nullptr : &it->second;
    }

    const VariableDef* variable(const std::string& name) const {
        const auto it = variables_.find(name);
        if (it == variables_.end()) return nullptr;
        VariableDef& v = it->second;
        if (v.state == 1) throw ConfigError(v.where + ": variable '" + name + "' depends on itself");
        if (v.state == 0) {
            v.state = 1;
            v.value = without_loop_variables([&] { return constant(v.text, v.where); });
            v.state = 2;
        }
        return &v;
    }

    int curve(const std::string& name) const {
        const auto it = curve_index_.find(name);
        if (it == curve_index_.end()) return -1;
        CurveDef& c = curves_[it->second];
        if (c.state == 1) throw ConfigError(c.where + ": curve '" + name + "' depends on itself");
        if (c.state == 0) {
            c.state = 1;
            without_loop_variables([&] {
                for (const auto& row : c.rows) {
                    if (row.size() != 2)
                        throw ConfigError(c.where + ": each point of a curve must be 'position value'");
                    const double x = constant(row[0], c.where), y = constant(row[1], c.where);
                    if (!c.curve.empty() && x <= c.curve.back().first)
                        throw ConfigError(c.where + ": curve points must be sorted by increasing position");
                    c.curve.emplace_back(x, y);
                }
            });
            if (c.curve.size() < 2) throw ConfigError(c.where + ": a curve needs at least 2 points");
            c.state = 2;
        }
        return it->second;
    }

    int function(const std::string& name) const {
        const auto it = function_index_.find(name);
        if (it == function_index_.end()) return -1;
        FunctionDef& f = functions_[it->second];
        if (f.state == 1) throw ConfigError(f.where + ": function '" + name + "' calls itself");
        if (f.state == 0) {
            f.state = 1;
            without_loop_variables([&] {
                f.block = make_block(f.params, f.lets);
                f.value = compile(f.value_text, f.block.names, f.where);
            });
            f.state = 2;
        }
        return it->second;
    }

    mutable std::map<std::string, VariableDef> variables_;
    mutable std::vector<CurveDef> curves_;
    std::map<std::string, int> curve_index_;
    mutable std::vector<FunctionDef> functions_;
    std::map<std::string, int> function_index_;
    mutable std::map<std::string, double> loop_variables_;
    mutable int loops_hidden_ = 0;
};

// Recursive-descent parser emitting instructions for a stack machine.
class Parser {
public:
    Parser(const Library& lib, const std::string& text, const std::vector<std::string>& scope,
           const std::string& where)
        : lib_(lib), text_(text), scope_(scope), where_(where) {}

    Program parse() {
        next();
        parse_or();
        if (kind_ != Kind::End) fail("unexpected '" + token_ + "'");
        return program_;
    }

private:
    enum class Kind { End, Number, Name, Symbol };

    [[noreturn]] void fail(const std::string& message) const {
        throw ConfigError(where_ + ": " + message + " in '" + text_ + "'");
    }

    void next() {
        while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_]))) ++pos_;
        if (pos_ >= text_.size()) {
            kind_ = Kind::End;
            token_ = "end";
            return;
        }
        const char c = text_[pos_];
        if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
            char* end = nullptr;
            number_ = std::strtod(text_.c_str() + pos_, &end);
            const std::size_t len = static_cast<std::size_t>(end - (text_.c_str() + pos_));
            if (len == 0) fail("bad number");
            token_ = text_.substr(pos_, len);
            pos_ += len;
            kind_ = Kind::Number;
            return;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            const std::size_t start = pos_;
            while (pos_ < text_.size() && (std::isalnum(static_cast<unsigned char>(text_[pos_])) || text_[pos_] == '_')) ++pos_;
            token_ = text_.substr(start, pos_ - start);
            kind_ = Kind::Name;
            if (token_ == "and") { kind_ = Kind::Symbol; token_ = "&&"; }
            else if (token_ == "or") { kind_ = Kind::Symbol; token_ = "||"; }
            else if (token_ == "not") { kind_ = Kind::Symbol; token_ = "!"; }
            return;
        }
        static const char* two_char[] = {"<=", ">=", "==", "!=", "&&", "||"};
        for (const char* op : two_char) {
            if (text_.compare(pos_, 2, op) == 0) {
                token_ = op;
                pos_ += 2;
                kind_ = Kind::Symbol;
                return;
            }
        }
        if (std::string("+-*/^<>!(),").find(c) == std::string::npos) fail(std::string("unexpected character '") + c + "'");
        token_ = std::string(1, c);
        ++pos_;
        kind_ = Kind::Symbol;
    }

    bool accept(const char* symbol) {
        if (kind_ == Kind::Symbol && token_ == symbol) {
            next();
            return true;
        }
        return false;
    }

    void expect(const char* symbol) {
        if (!accept(symbol)) fail(std::string("expected '") + symbol + "' before '" + token_ + "'");
    }

    void emit(Op op, int a = 0, double k = 0, int stack_change = 0) {
        program_.code.push_back({op, a, k});
        depth_ += stack_change;
        if (depth_ > kMaxStack) fail("expression too complex");
    }

    void binary(Op op) { emit(op, 0, 0, -1); }

    void parse_or() {
        parse_and();
        while (accept("||")) { parse_and(); binary(Op::Or); }
    }
    void parse_and() {
        parse_compare();
        while (accept("&&")) { parse_compare(); binary(Op::And); }
    }
    void parse_compare() {
        parse_add();
        static const std::pair<const char*, Op> ops[] = {{"<=", Op::Le}, {">=", Op::Ge}, {"==", Op::Eq},
                                                        {"!=", Op::Ne}, {"<", Op::Lt},  {">", Op::Gt}};
        for (const auto& [symbol, op] : ops) {
            if (accept(symbol)) {
                parse_add();
                binary(op);
                return;
            }
        }
    }
    void parse_add() {
        parse_mul();
        for (;;) {
            if (accept("+")) { parse_mul(); binary(Op::Add); }
            else if (accept("-")) { parse_mul(); binary(Op::Sub); }
            else return;
        }
    }
    void parse_mul() {
        parse_unary();
        for (;;) {
            if (accept("*")) { parse_unary(); binary(Op::Mul); }
            else if (accept("/")) { parse_unary(); binary(Op::Div); }
            else return;
        }
    }
    void parse_unary() {
        if (accept("-")) { parse_unary(); emit(Op::Neg); }
        else if (accept("+")) parse_unary();
        else if (accept("!")) { parse_unary(); emit(Op::Not); }
        else parse_power();
    }
    void parse_power() {
        parse_primary();
        if (accept("^")) { parse_unary(); binary(Op::Pow); }  // right-associative
    }

    void parse_primary() {
        if (kind_ == Kind::Number) {
            emit(Op::Const, 0, number_, +1);
            next();
            return;
        }
        if (accept("(")) {
            parse_or();
            expect(")");
            return;
        }
        if (kind_ != Kind::Name) fail("expected a value before '" + token_ + "'");

        const std::string name = token_;
        next();
        if (accept("(")) {
            int args = 0;
            if (!accept(")")) {
                do {
                    parse_or();
                    ++args;
                } while (accept(","));
                expect(")");
            }
            call(name, args);
            return;
        }
        for (int i = static_cast<int>(scope_.size()) - 1; i >= 0; --i) {
            if (scope_[i] == name) {
                emit(Op::Load, i, 0, +1);
                return;
            }
        }
        if (name == "pi") {
            emit(Op::Const, 0, std::numbers::pi, +1);
            return;
        }
        if (const double* loop_value = lib_.loop_variable(name)) {
            emit(Op::Const, 0, *loop_value, +1);
            return;
        }
        if (const auto* v = lib_.variable(name)) {
            emit(Op::Const, 0, v->value, +1);
            return;
        }
        fail("unknown name '" + name + "'");
    }

    void call(const std::string& name, int args) {
        auto check_args = [&](int expected) {
            if (args != expected)
                fail("'" + name + "' takes " + std::to_string(expected) + " argument(s), got " + std::to_string(args));
        };
        for (int id = 0; id < static_cast<int>(std::size(kBuiltins)); ++id) {
            if (name == kBuiltins[id].name) {
                check_args(kBuiltins[id].args);
                emit(Op::Builtin, id, 0, 1 - args);
                return;
            }
        }
        if (const int f = lib_.function(name); f >= 0) {
            check_args(static_cast<int>(lib_.functions_[f].params.size()));
            emit(Op::Call, f, 0, 1 - args);
            return;
        }
        if (const int c = lib_.curve(name); c >= 0) {
            check_args(1);
            emit(Op::Curve, c);
            return;
        }
        fail("unknown function '" + name + "'");
    }

    const Library& lib_;
    const std::string& text_;
    const std::vector<std::string>& scope_;
    const std::string& where_;
    std::size_t pos_ = 0;
    Kind kind_ = Kind::End;
    std::string token_;
    double number_ = 0;
    Program program_;
    int depth_ = 0;
};

inline Program Library::compile(const std::string& text, const std::vector<std::string>& scope,
                                const std::string& where) const {
    return Parser(*this, text, scope, where).parse();
}

}  // namespace expr
