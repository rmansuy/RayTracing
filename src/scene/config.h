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

#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "scene/expr.h"
#include "core/vec3.h"

class Section {
public:
    std::string type, name, file;
    int line = 0;

    std::string where(int at_line = 0) const {
        std::string s = file + ":" + std::to_string(at_line ? at_line : line) + ": [" + type;
        if (!name.empty()) s += " " + name;
        return s + "]";
    }
    std::string where_of(const std::string& key) const {
        const auto it = lines_.find(key);
        return where(it == lines_.end() ? 0 : it->second);
    }

    bool has(const std::string& key) const { return values_.count(key) != 0; }

    std::vector<std::string> keys() const {
        std::vector<std::string> out;
        for (const auto& [key, tokens] : values_) out.push_back(key);
        return out;
    }

    std::vector<double> numbers(const std::string& key, std::size_t expected = 0) const {
        const auto& tokens = raw(key);
        const std::string context = where_of(key) + " '" + key + "'";
        if (expected && tokens.size() != expected) {
            throw ConfigError(context + " expects " + std::to_string(expected) + " value(s), got " +
                              std::to_string(tokens.size()) + " (write expressions without spaces)");
        }
        std::vector<double> out;
        for (const auto& t : tokens) out.push_back(value_of(t, context));
        return out;
    }

    double number(const std::string& key) const { return numbers(key, 1)[0]; }
    double number(const std::string& key, double fallback) const { return has(key) ? number(key) : fallback; }

    int integer(const std::string& key) const {
        const double v = number(key);
        if (v != static_cast<int>(v)) throw ConfigError(where_of(key) + " '" + key + "' must be a whole number");
        return static_cast<int>(v);
    }
    int integer(const std::string& key, int fallback) const { return has(key) ? integer(key) : fallback; }

    Vec3 vec3(const std::string& key) const {
        const auto v = numbers(key, 3);
        return {v[0], v[1], v[2]};
    }

    // The whole value as one text (an expression, a name or a list of names).
    std::string text(const std::string& key) const {
        std::string s;
        for (const auto& t : raw(key)) s += (s.empty() ? "" : " ") + t;
        return s;
    }

    std::vector<std::string> words(const std::string& key) const { return raw(key); }

    bool flag(const std::string& key, bool fallback) const {
        if (!has(key)) return fallback;
        const std::string v = text(key);
        if (v == "yes" || v == "true" || v == "1") return true;
        if (v == "no" || v == "false" || v == "0") return false;
        throw ConfigError(where_of(key) + " '" + key + "' must be yes or no");
    }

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
    std::vector<std::vector<double>> rows() const {
        std::vector<std::vector<double>> out;
        for (const auto& row : row_tokens()) {
            out.emplace_back();
            for (const auto& t : row) out.back().push_back(value_of(t, where()));
        }
        return out;
    }

    // ---- used by Config while reading the file

    void set(const std::string& key, std::vector<std::string> tokens, int at_line) {
        if (key.rfind("let ", 0) == 0) {
            std::string let_name = key.substr(4);
            let_name.erase(0, let_name.find_first_not_of(' '));
            std::string expression;
            for (const auto& t : tokens) expression += (expression.empty() ? "" : " ") + t;
            lets_.push_back({let_name, expression, where(at_line)});
            return;
        }
        if (key.find(' ') != std::string::npos) throw ConfigError(where(at_line) + " key '" + key + "' contains a space");
        if (has(key)) throw ConfigError(where(at_line) + " key '" + key + "' is defined twice");
        values_[key] = std::move(tokens);
        lines_[key] = at_line;
    }
    void add_row(std::vector<std::string> row) { rows_.push_back(std::move(row)); }
    void set_library(std::shared_ptr<const expr::Library> lib) { lib_ = std::move(lib); }

    void report_unused(std::ostream& out) const {
        for (const auto& [key, at_line] : lines_) {
            if (!used_.count(key)) out << "warning: " << where(at_line) << " unknown key '" << key << "' (ignored)\n";
        }
        if (!rows_.empty() && !rows_used_) out << "warning: " << where() << " rows of values are ignored here\n";
        if (!lets_.empty() && !lets_used_) out << "warning: " << where() << " 'let' lines are ignored here\n";
    }

private:
    const std::vector<std::string>& raw(const std::string& key) const {
        const auto it = values_.find(key);
        if (it == values_.end()) throw ConfigError(where() + " missing key '" + key + "'");
        used_.insert(key);
        return it->second;
    }

    double value_of(const std::string& token, const std::string& context) const {
        char* end = nullptr;
        const double v = std::strtod(token.c_str(), &end);
        if (!token.empty() && *end == '\0') return v;
        if (!lib_) throw ConfigError(context + ": '" + token + "' is not a number");
        return lib_->constant(token, context);
    }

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
    static Config load(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw ConfigError("cannot open scene file '" + path + "'");

        Config config;
        std::string line_text;
        for (int line = 1; std::getline(in, line_text); ++line) {
            if (const auto hash = line_text.find('#'); hash != std::string::npos) line_text.erase(hash);
            const std::string text = trim(line_text);
            if (text.empty()) continue;
            const std::string where = path + ":" + std::to_string(line);

            if (text.front() == '[') {
                if (text.back() != ']') throw ConfigError(where + ": missing ']'");
                std::istringstream words(text.substr(1, text.size() - 2));
                Section s;
                s.file = path;
                s.line = line;
                words >> s.type;
                std::getline(words, s.name);
                s.name = trim(s.name);
                if (s.type.empty()) throw ConfigError(where + ": empty section name");
                config.sections_.push_back(std::move(s));
                continue;
            }
            if (config.sections_.empty()) throw ConfigError(where + ": expected a [section] first");
            Section& s = config.sections_.back();

            if (const auto eq = text.find('='); eq != std::string::npos && text.compare(eq, 2, "==") != 0) {
                const std::string key = trim(text.substr(0, eq));
                if (key.empty()) throw ConfigError(where + ": missing key before '='");
                std::istringstream words(text.substr(eq + 1));
                std::vector<std::string> tokens;
                for (std::string w; words >> w;) tokens.push_back(w);
                if (tokens.empty()) throw ConfigError(where + ": missing value for '" + key + "'");
                s.set(key, std::move(tokens), line);
            } else {
                std::istringstream words(text);
                std::vector<std::string> row;
                for (std::string w; words >> w;) row.push_back(w);
                s.add_row(std::move(row));
            }
        }
        config.build_library();
        return config;
    }

    // The single section of this type (and name). Error if absent or repeated.
    const Section& get(const std::string& type, const std::string& name = "") const {
        const Section* found = nullptr;
        for (const auto& s : sections_) {
            if (s.type != type || (!name.empty() && s.name != name)) continue;
            if (found) throw ConfigError(s.where() + " is defined twice");
            found = &s;
        }
        if (!found) throw ConfigError("scene file: missing section [" + type + (name.empty() ? "" : " " + name) + "]");
        return *found;
    }

    std::vector<const Section*> all(const std::string& type) const {
        std::vector<const Section*> out;
        for (const auto& s : sections_)
            if (s.type == type) out.push_back(&s);
        return out;
    }

    const std::vector<Section>& sections() const { return sections_; }
    const expr::Library& library() const { return *library_; }
    std::shared_ptr<const expr::Library> shared_library() const { return library_; }

    void report_unused(std::ostream& out, const std::set<std::string>& known_types) const {
        for (const auto& s : sections_) {
            if (!known_types.count(s.type)) {
                out << "warning: " << s.where() << " unknown section type (ignored)\n";
                continue;
            }
            s.report_unused(out);
        }
    }

private:
    // Registers [variables], [curve] and [function] sections so expressions can use them.
    void build_library() {
        auto lib = std::make_shared<expr::Library>();
        for (const Section* s : all("variables")) {
            for (const auto& key : s->keys()) lib->define_variable(key, s->text(key), s->where_of(key));
        }
        for (const Section* s : all("curve")) {
            if (s->name.empty()) throw ConfigError(s->where() + " a curve needs a name: [curve my_name]");
            lib->define_curve(s->name, s->row_tokens(), s->where());
        }
        for (const Section* s : all("function")) {
            if (s->name.empty()) throw ConfigError(s->where() + " a function needs a name: [function my_name]");
            const std::vector<std::string> params = s->has("args") ? s->words("args") : std::vector<std::string>{};
            lib->define_function(s->name, params, s->lets(), s->text("value"), s->where_of("value"));
        }
        library_ = lib;
        for (auto& s : sections_) s.set_library(library_);
    }

    static std::string trim(const std::string& s) {
        const auto b = s.find_first_not_of(" \t\r");
        if (b == std::string::npos) return "";
        return s.substr(b, s.find_last_not_of(" \t\r") - b + 1);
    }

    std::vector<Section> sections_;
    std::shared_ptr<expr::Library> library_;
};
