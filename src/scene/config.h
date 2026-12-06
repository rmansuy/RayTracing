#pragma once

// Reader for the scene description text file (see data/scene.txt).
//
// Format:
//   # comment (until end of line)
//   [type name]          starts a section; the name is optional
//   key = value          a value: words, numbers, or an expression (see expr.h)
//   let name = expr      a named intermediate value, usable by the following lines
//   -2.30 0.90           a row of values (curve points, copy positions)
//
// Wherever a number is expected, a variable name or an expression written without
// spaces (e.g. 2*pi or -front_axle) is accepted too.
//
// Every error message gives the file and line, and keys that are never read
// (typically typos) are reported as warnings.

#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <ostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "core/vec3.h"
#include "scene/expr.h"

class Section {
public:
    std::string type, name, file;
    int line = 0;

    std::string where(int at_line = 0) const;
    std::string where_of(const std::string& key) const;

    bool has(const std::string& key) const { return values_.count(key) != 0; }

    std::vector<std::string> keys() const;

    std::vector<double> numbers(const std::string& key, std::size_t expected = 0) const;

    double number(const std::string& key) const { return numbers(key, 1)[0]; }
    double number(const std::string& key, double fallback) const { return has(key) ? number(key) : fallback; }

    int integer(const std::string& key) const;
    int integer(const std::string& key, int fallback) const { return has(key) ? integer(key) : fallback; }

    Vec3 vec3(const std::string& key) const;

    // The whole value as one text (an expression, a name or a list of names).
    std::string text(const std::string& key) const;

    std::vector<std::string> words(const std::string& key) const { return raw(key); }

    bool flag(const std::string& key, bool fallback) const;

    // ---- values that must lie in a range: read and checked at once (the fallback is
    // used, unchecked, when the key is absent)
    double positive(const std::string& key) const;
    double positive(const std::string& key, double fallback) const;
    double non_negative(const std::string& key) const;
    double non_negative(const std::string& key, double fallback) const;
    double between(const std::string& key, double low, double high, double fallback) const;  // bounds included
    int integer_between(const std::string& key, int low, int high, int fallback) const;
    // One of the words of `choices`.
    std::string choice(const std::string& key, std::initializer_list<const char*> choices,
                       const std::string& fallback) const;

    // Error about the value of `key`: "file:line: [section] 'key' <message>".
    [[noreturn]] void fail(const std::string& key, const std::string& message) const;

    // "repeat = name count": calls `build` count times, the variable `name` taking the
    // values 0, 1, 2... in the formulas read meanwhile. Without "repeat", calls it once.
    void repeated(const std::function<void()>& build, int max_count = 100000) const;

    // "let" lines, in file order.
    const std::vector<expr::Let>& lets() const {
        lets_used_ = true;
        return lets_;
    }

    // Rows of values written without "key =", as text or evaluated.
    const std::vector<std::vector<std::string>>& row_tokens() const {
        rows_used_ = true;
        return rows_;
    }
    std::vector<std::vector<double>> rows() const;

    // ---- used by Config while reading the file

    void set(const std::string& key, std::vector<std::string> tokens, int at_line);
    void add_row(std::vector<std::string> row) { rows_.push_back(std::move(row)); }
    void set_library(std::shared_ptr<const expr::Library> lib) { lib_ = std::move(lib); }

    void report_unused(std::ostream& out) const;

private:
    const std::vector<std::string>& raw(const std::string& key) const;

    double value_of(const std::string& token, const std::string& context) const;

    std::map<std::string, std::vector<std::string>> values_;
    std::map<std::string, int> lines_;
    std::vector<std::vector<std::string>> rows_;
    std::vector<expr::Let> lets_;
    std::shared_ptr<const expr::Library> lib_;
    mutable std::set<std::string> used_;
    mutable bool rows_used_ = false, lets_used_ = false;
};

class Config {
public:
    static Config load(const std::string& path);

    // The single section of this type (and name). Error if absent or repeated.
    const Section& get(const std::string& type, const std::string& name = "") const;

    std::vector<const Section*> all(const std::string& type) const;

    const std::vector<Section>& sections() const { return sections_; }
    const expr::Library& library() const { return *library_; }
    std::shared_ptr<const expr::Library> shared_library() const { return library_; }

    void report_unused(std::ostream& out, const std::set<std::string>& known_types) const;

private:
    // Registers [variables], [curve], [image] and [function] sections so expressions can use them.
    void build_library();

    static std::string trim(const std::string& s);

    std::vector<Section> sections_;
    std::shared_ptr<expr::Library> library_;
};
