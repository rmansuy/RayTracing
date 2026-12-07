#include "gpu/formula_wgsl.h"

#include <bit>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "core/formula.h"

namespace gpu {

namespace {

// A constant as the shading language writes it, to the last digit.
std::string number(float value) {
    char text[64];
    if (std::isfinite(value)) {
        std::snprintf(text, sizeof text, "%.9g", static_cast<double>(value));
        std::string s = text;
        if (s.find_first_of(".e") == std::string::npos) s += ".0";
        return value < 0 ? "(" + s + ")" : s;
    }
    std::snprintf(text, sizeof text, "bitcast<f32>(0x%08xu)", std::bit_cast<std::uint32_t>(value));
    return text;
}

std::string builtin(std::uint32_t id, const std::string& a, const std::string& b, const std::string& c) {
    switch (id) {
        case expr::kAbs: return "abs(" + a + ")";
        case expr::kSqrt: return "sqrt(" + a + ")";
        case expr::kSq: return "(" + a + " * " + a + ")";
        case expr::kPow: return "power(" + a + ", " + b + ")";
        case expr::kExp: return "exp(" + a + ")";
        case expr::kLog: return "log(" + a + ")";
        case expr::kSin: return "sin(" + a + ")";
        case expr::kCos: return "cos(" + a + ")";
        case expr::kTan: return "tan(" + a + ")";
        case expr::kAsin: return "asin(" + a + ")";
        case expr::kAcos: return "acos(" + a + ")";
        case expr::kAtan: return "atan(" + a + ")";
        case expr::kAtan2: return "atan2(" + a + ", " + b + ")";
        case expr::kHypot: return "sqrt(" + a + " * " + a + " + " + b + " * " + b + ")";
        case expr::kMin: return "min(" + a + ", " + b + ")";
        case expr::kMax: return "max(" + a + ", " + b + ")";
        case expr::kClamp: return "min(max(" + a + ", " + b + "), " + c + ")";
        case expr::kFloor: return "floor(" + a + ")";
        case expr::kCeil: return "ceil(" + a + ")";
        case expr::kRound: return "round_away(" + a + ")";
        case expr::kSign: return "sign(" + a + ")";
        case expr::kSpow: return "signed_power(" + a + ", " + b + ")";
        case expr::kSmoothstep: return "smooth_step(" + a + ", " + b + ", " + c + ")";
        case expr::kMix: return "(" + a + " + (" + b + " - " + a + ") * " + c + ")";
        case expr::kIf: return "select(" + c + ", " + b + ", " + a + " != 0.0)";
        case expr::kMod: return "(" + a + " - " + b + " * floor(" + a + " / " + b + "))";
        case expr::kRad: return "(" + a + " * 0.017453292519943295)";
        case expr::kNoise: return "noise3(" + a + ", " + b + ", " + c + ")";
        case expr::kFbm: return "fbm3(" + a + ", " + b + ", " + c + ")";
        case expr::kRand: return "random_of(" + a + ", " + b + ")";
    }
    throw std::runtime_error("formula: unknown builtin");
}

// One formula as a function. The stack of the machine becomes names: every value pushed
// gets its own (t0, t1...), the slots are variables (s0, s1...).
std::string function(const Tables& tables, std::uint32_t index) {
    using expr::Op;
    const Program& p = tables.programs[index];
    std::string out = "fn formula_" + std::to_string(index) + "(p: vec3f) -> vec3f {\n";
    const std::uint32_t slots = std::max({p.slots, p.results + 3, 3u});
    std::vector<bool> written(slots, false);
    for (std::uint32_t k = 0; k < slots; ++k) {
        out += "    var s" + std::to_string(k) + " = " + (k == 0 ? "p.x" : k == 1 ? "p.y" : k == 2 ? "p.z" : "0.0") + ";\n";
        written[k] = k < 3;
    }

    std::vector<std::string> stack;
    int names = 0;
    auto push = [&](const std::string& value) {
        const std::string name = "t" + std::to_string(names++);
        out += "    let " + name + " = " + value + ";\n";
        stack.push_back(name);
    };
    auto pop = [&] {
        if (stack.empty()) throw std::runtime_error("formula: takes a value that is not there");
        const std::string top = stack.back();
        stack.pop_back();
        return top;
    };
    auto binary = [&](const char* sign) {
        const std::string b = pop(), a = pop();
        push("(" + a + " " + sign + " " + b + ")");
    };
    auto compare = [&](const char* sign) {
        const std::string b = pop(), a = pop();
        push("truth(" + a + " " + sign + " " + b + ")");
    };
    auto slot = [&](std::uint32_t k) {
        if (k >= slots) throw std::runtime_error("formula: slot out of its table");
        return "s" + std::to_string(k);
    };

    for (std::uint32_t pc = p.first; pc < p.first + p.count; ++pc) {
        const Instr in = tables.code[pc];
        switch (static_cast<Op>(in.op)) {
            case Op::Const: push(number(std::bit_cast<float>(in.arg))); break;
            case Op::Load: push(slot(in.arg)); break;
            case Op::Store:
                out += "    " + slot(in.arg) + " = " + pop() + ";\n";
                written[in.arg] = true;
                break;
            case Op::Add: binary("+"); break;
            case Op::Sub: binary("-"); break;
            case Op::Mul: binary("*"); break;
            case Op::Div: binary("/"); break;
            case Op::Pow: {
                const std::string b = pop(), a = pop();
                push("power(" + a + ", " + b + ")");
                break;
            }
            case Op::Neg: push("(-" + pop() + ")"); break;
            case Op::Not: push("truth(" + pop() + " == 0.0)"); break;
            case Op::Lt: compare("<"); break;
            case Op::Gt: compare(">"); break;
            case Op::Le: compare("<="); break;
            case Op::Ge: compare(">="); break;
            case Op::Eq: compare("=="); break;
            case Op::Ne: compare("!="); break;
            case Op::And: {
                const std::string b = pop(), a = pop();
                push("truth(" + a + " != 0.0 && " + b + " != 0.0)");
                break;
            }
            case Op::Or: {
                const std::string b = pop(), a = pop();
                push("truth(" + a + " != 0.0 || " + b + " != 0.0)");
                break;
            }
            case Op::Builtin: {
                if (in.arg >= std::size(expr::kBuiltins)) throw std::runtime_error("formula: unknown builtin");
                std::string args[3];
                for (int k = expr::kBuiltins[in.arg].args - 1; k >= 0; --k) args[k] = pop();
                push(builtin(in.arg, args[0], args[1], args[2]));
                break;
            }
            case Op::Curve: push("spline(" + std::to_string(in.arg) + "u, " + pop() + ")"); break;
            case Op::Image: {
                const std::string v = pop(), u = pop();
                push("brightness(picture_at(" + std::to_string(in.arg) + "u, " + u + ", " + v + "))");
                break;
            }
            default: throw std::runtime_error("formula: unknown instruction");
        }
    }
    out += "    return vec3f(" + slot(p.results) + ", " + slot(p.results + 1) + ", " + slot(p.results + 2) + ");\n}\n\n";
    return out;
}

}  // namespace

std::string formulas_to_wgsl(const Tables& tables) {
    std::string out = "// The formulas of the scene, translated when it was loaded (src/gpu/formula_wgsl.cpp).\n\n";
    for (std::uint32_t i = 0; i < tables.programs.size(); ++i) out += function(tables, i);
    out += "// The values of a formula at the point p (those it does not give are 0 or mean nothing).\n"
           "fn formula(program: u32, p: vec3f) -> vec3f {\n    switch program {\n";
    for (std::uint32_t i = 0; i < tables.programs.size(); ++i)
        out += "        case " + std::to_string(i) + "u { return formula_" + std::to_string(i) + "(p); }\n";
    out += "        default { return vec3f(0.0); }\n    }\n}\n";
    return out;
}

}  // namespace gpu
