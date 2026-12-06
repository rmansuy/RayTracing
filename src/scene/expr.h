#pragma once

// Small expression language used by the scene file.
//
//   numbers      1.5   -2   3e-2   pi
//   operators    + - * / ^   < <= > >= == !=   and or not   ( )
//   names        parameters (x, y, z, u, v...), "let" values, [variables]
//   calls        built-in functions (see kBuiltins), [function] sections,
//                [curve] sections (called with one argument: the position) and
//                [image] sections (called with two: the position u, v in the picture)
//   loop values  the variable of a "repeat = name count" line (0, 1, 2...)
//
// Comparisons and logic give 1 (true) or 0 (false). Expressions are compiled once
// into a compact list of instructions (see core/formula.h), then evaluated quickly many
// times. The functions of the file are copied into the programs that use them.

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/formula.h"
#include "scene/png_image.h"

struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

namespace expr {

// A named value computed from an expression ("let name = expression").
struct Let {
    std::string name, text, where;
};

class Parser;

// Holds everything expressions can refer to: variables, curves, pictures and functions.
// Definitions are compiled on first use, which also detects definitions that
// depend on themselves.
class Library {
public:
    void define_variable(const std::string& name, std::string text, std::string where);

    void define_curve(const std::string& name, std::vector<std::vector<std::string>> rows, std::string where);

    // A picture, called in the expressions as name(u, v): its brightness there.
    void define_image(const std::string& name, Picture image, const std::string& where);

    // Number of the picture of that name in the tables, or -1.
    int image(const std::string& name) const;

    void define_function(const std::string& name, std::vector<std::string> params, std::vector<Let> lets,
                         std::string value, std::string where);

    // Loop variable of a "repeat" line. It is visible to the expressions compiled while it
    // is set, but not inside functions, curves or regions (pass it to them as an argument).
    void set_loop_variable(const std::string& name, double value, const std::string& where) const;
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

    // Compiles `text`; the names in `scope` refer to slots 0, 1, 2... The program leaves
    // its value on the stack. `scratch`: first slot it may use for the values of the
    // functions it calls (by default, right after the names).
    Program compile(const std::string& text, const std::vector<std::string>& scope, const std::string& where,
                    int scratch = -1) const;

    // Compiles several expressions sharing "let" values into one program: the parameters
    // are in the first slots, each "let" then fills the next one, and the results come
    // last, at `results`.
    Procedure procedure(const std::vector<std::string>& params, const std::vector<Let>& lets,
                        const std::vector<Let>& outputs) const;

    // The curves and pictures the compiled programs refer to.
    std::shared_ptr<const Tables> tables() const { return tables_; }

    // Value of an expression that uses no parameter (numbers in the scene file).
    double constant(const std::string& text, const std::string& where) const;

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
    };
    struct FunctionDef {
        std::string name;
        std::vector<std::string> params;
        std::vector<Let> lets;
        std::string value_text, where;
        int state = 0;
        Program body;  // parameters in the first slots; leaves the value on the stack
    };

    // The "let" values then the outputs, each stored in its slot, but for the last output
    // if `keep_last` (left on the stack).
    Program compile_block(const std::vector<std::string>& params, const std::vector<Let>& lets,
                          const std::vector<Let>& outputs, bool keep_last) const;

    void check_new_name(const std::string& name, const std::string& where) const;

    const double* loop_variable(const std::string& name) const;

    const VariableDef* variable(const std::string& name) const;

    int curve(const std::string& name) const;

    int function(const std::string& name) const;

    mutable std::map<std::string, VariableDef> variables_;
    mutable std::vector<CurveDef> curves_;
    std::map<std::string, int> curve_index_;
    mutable std::vector<FunctionDef> functions_;
    std::map<std::string, int> function_index_;
    std::map<std::string, int> image_index_;
    std::shared_ptr<Tables> tables_ = std::make_shared<Tables>();
    mutable std::map<std::string, double> loop_variables_;
    mutable int loops_hidden_ = 0;
};

}  // namespace expr
