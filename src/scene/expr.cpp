#include "scene/expr.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace expr {

void Library::define_variable(const std::string& name, std::string text, std::string where) {
    check_new_name(name, where);
    VariableDef v;
    v.text = std::move(text);
    v.where = std::move(where);
    variables_[name] = std::move(v);
}

void Library::define_curve(const std::string& name, std::vector<std::vector<std::string>> rows, std::string where) {
    check_new_name(name, where);
    curve_index_[name] = static_cast<int>(curves_.size());
    tables_->curves.emplace_back();
    CurveDef c;
    c.name = name;
    c.rows = std::move(rows);
    c.where = std::move(where);
    curves_.push_back(std::move(c));
}

void Library::define_image(const std::string& name, Picture image, const std::string& where) {
    check_new_name(name, where);
    image_index_[name] = static_cast<int>(tables_->images.size());
    tables_->images.push_back(std::move(image));
}

int Library::image(const std::string& name) const {
    const auto it = image_index_.find(name);
    return it == image_index_.end() ? -1 : it->second;
}

void Library::define_function(const std::string& name, std::vector<std::string> params, std::vector<Let> lets, std::string value, std::string where) {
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

void Library::set_loop_variable(const std::string& name, double value, const std::string& where) const {
    if (!loop_variables_.count(name)) check_new_name(name, where);
    loop_variables_[name] = value;
}

Program Library::compile_block(const std::vector<std::string>& params, const std::vector<Let>& lets,
                               const std::vector<Let>& outputs, bool keep_last) const {
    const std::size_t total = params.size() + lets.size() + outputs.size();
    if (total > static_cast<std::size_t>(kMaxSlots))
        throw ConfigError((lets.empty() ? std::string("block") : lets.back().where) + ": too many values (max " +
                          std::to_string(kMaxSlots) + ")");
    std::vector<std::string> names = params;
    Program all;
    all.slots = static_cast<int>(total);
    int slot = static_cast<int>(params.size());
    auto add = [&](const Let& item, bool store) {
        const Program one = compile(item.text, names, item.where, static_cast<int>(total));
        all.code.insert(all.code.end(), one.code.begin(), one.code.end());
        all.slots = std::max(all.slots, one.slots);
        all.stack = std::max(all.stack, one.stack);
        if (store) all.code.push_back({Op::Store, slot, 0});
        ++slot;
    };
    for (const Let& let : lets) {
        for (const auto& n : names)
            if (n == let.name) throw ConfigError(let.where + ": '" + let.name + "' is already defined");
        add(let, true);
        names.push_back(let.name);
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) add(outputs[i], !(keep_last && i + 1 == outputs.size()));
    return all;
}

Procedure Library::procedure(const std::vector<std::string>& params, const std::vector<Let>& lets,
                             const std::vector<Let>& outputs) const {
    return {compile_block(params, lets, outputs, false), static_cast<int>(params.size() + lets.size())};
}

double Library::constant(const std::string& text, const std::string& where) const {
    double slots[kMaxSlots];
    return run(compile(text, {}, where), *tables_, slots);
}

void Library::check_new_name(const std::string& name, const std::string& where) const {
    if (variables_.count(name) || curve_index_.count(name) || function_index_.count(name) ||
        image_index_.count(name) || loop_variables_.count(name))
        throw ConfigError(where + ": the name '" + name + "' is already used");
    for (const auto& b : kBuiltins)
        if (name == b.name) throw ConfigError(where + ": '" + name + "' is a built-in function name");
    if (name == "pi") throw ConfigError(where + ": 'pi' is a reserved name");
}

const double* Library::loop_variable(const std::string& name) const {
    if (loops_hidden_ > 0) return nullptr;
    const auto it = loop_variables_.find(name);
    return it == loop_variables_.end() ? nullptr : &it->second;
}

const Library::VariableDef* Library::variable(const std::string& name) const {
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

int Library::curve(const std::string& name) const {
    const auto it = curve_index_.find(name);
    if (it == curve_index_.end()) return -1;
    CurveDef& c = curves_[it->second];
    if (c.state == 1) throw ConfigError(c.where + ": curve '" + name + "' depends on itself");
    if (c.state == 0) {
        c.state = 1;
        Curve curve;
        without_loop_variables([&] {
            for (const auto& row : c.rows) {
                if (row.size() != 2)
                    throw ConfigError(c.where + ": each point of a curve must be 'position value'");
                const double x = constant(row[0], c.where), y = constant(row[1], c.where);
                if (!curve.empty() && x <= curve.back().first)
                    throw ConfigError(c.where + ": curve points must be sorted by increasing position");
                curve.emplace_back(x, y);
            }
        });
        if (curve.size() < 2) throw ConfigError(c.where + ": a curve needs at least 2 points");
        tables_->curves[it->second] = std::move(curve);
        c.state = 2;
    }
    return it->second;
}

int Library::function(const std::string& name) const {
    const auto it = function_index_.find(name);
    if (it == function_index_.end()) return -1;
    FunctionDef& f = functions_[it->second];
    if (f.state == 1) throw ConfigError(f.where + ": function '" + name + "' calls itself");
    if (f.state == 0) {
        f.state = 1;
        without_loop_variables([&] {
            f.body = compile_block(f.params, f.lets, {Let{"", f.value_text, f.where}}, true);
        });
        f.state = 2;
    }
    return it->second;
}

// Recursive-descent parser emitting instructions for a stack machine.
class Parser {
public:
    Parser(const Library& lib, const std::string& text, const std::vector<std::string>& scope,
           const std::string& where, int scratch)
        : lib_(lib), text_(text), scope_(scope), where_(where), scratch_(scratch) {
        program_.slots = scratch;
    }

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
        program_.stack = std::max(program_.stack, depth_);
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
            inline_call(lib_.functions_[f].body, args);
            return;
        }
        if (const int c = lib_.curve(name); c >= 0) {
            check_args(1);
            emit(Op::Curve, c);
            return;
        }
        if (const auto it = lib_.image_index_.find(name); it != lib_.image_index_.end()) {
            check_args(2);
            emit(Op::Image, it->second, 0, -1);
            return;
        }
        fail("unknown function '" + name + "'");
    }

    // Copies the body of a function here. Its arguments are on the stack; they go to
    // its first slots, placed after everything this program keeps (`scratch_`). Nothing
    // of this program is kept there, so the functions called one after the other, or
    // one inside the arguments of another, can all use the same slots.
    void inline_call(const Program& body, int args) {
        for (int i = args - 1; i >= 0; --i) emit(Op::Store, scratch_ + i, 0, -1);
        if (depth_ + body.stack > kMaxStack) fail("expression too complex");
        if (scratch_ + body.slots > kMaxSlots)
            fail("too many values (max " + std::to_string(kMaxSlots) + ")");
        program_.stack = std::max(program_.stack, depth_ + body.stack);
        program_.slots = std::max(program_.slots, scratch_ + body.slots);
        for (Instr in : body.code) {
            if (in.op == Op::Load || in.op == Op::Store) in.a += scratch_;
            program_.code.push_back(in);
        }
        depth_ += 1;  // its value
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
    int scratch_;
};

Program Library::compile(const std::string& text, const std::vector<std::string>& scope, const std::string& where,
                         int scratch) const {
    return Parser(*this, text, scope, where, scratch < 0 ? static_cast<int>(scope.size()) : scratch).parse();
}

}  // namespace expr
