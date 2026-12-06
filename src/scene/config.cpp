#include "scene/config.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

std::string Section::where(int at_line) const {
    std::string s = file + ":" + std::to_string(at_line ? at_line : line) + ": [" + type;
    if (!name.empty()) s += " " + name;
    return s + "]";
}

std::string Section::where_of(const std::string& key) const {
    const auto it = lines_.find(key);
    return where(it == lines_.end() ? 0 : it->second);
}

std::vector<std::string> Section::keys() const {
    std::vector<std::string> out;
    for (const auto& [key, tokens] : values_) out.push_back(key);
    return out;
}

std::vector<double> Section::numbers(const std::string& key, std::size_t expected) const {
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

int Section::integer(const std::string& key) const {
    const double v = number(key);
    if (v != static_cast<int>(v)) throw ConfigError(where_of(key) + " '" + key + "' must be a whole number");
    return static_cast<int>(v);
}

Vec3 Section::vec3(const std::string& key) const {
    const auto v = numbers(key, 3);
    return {v[0], v[1], v[2]};
}

std::string Section::text(const std::string& key) const {
    std::string s;
    for (const auto& t : raw(key)) s += (s.empty() ? "" : " ") + t;
    return s;
}

bool Section::flag(const std::string& key, bool fallback) const {
    if (!has(key)) return fallback;
    const std::string v = text(key);
    if (v == "yes" || v == "true" || v == "1") return true;
    if (v == "no" || v == "false" || v == "0") return false;
    throw ConfigError(where_of(key) + " '" + key + "' must be yes or no");
}

std::vector<std::vector<double>> Section::rows() const {
    std::vector<std::vector<double>> out;
    for (const auto& row : row_tokens()) {
        out.emplace_back();
        for (const auto& t : row) out.back().push_back(value_of(t, where()));
    }
    return out;
}

void Section::set(const std::string& key, std::vector<std::string> tokens, int at_line) {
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

void Section::report_unused(std::ostream& out) const {
    for (const auto& [key, at_line] : lines_) {
        if (!used_.count(key)) out << "warning: " << where(at_line) << " unknown key '" << key << "' (ignored)\n";
    }
    if (!rows_.empty() && !rows_used_) out << "warning: " << where() << " rows of values are ignored here\n";
    if (!lets_.empty() && !lets_used_) out << "warning: " << where() << " 'let' lines are ignored here\n";
}

const std::vector<std::string>& Section::raw(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end()) throw ConfigError(where() + " missing key '" + key + "'");
    used_.insert(key);
    return it->second;
}

double Section::value_of(const std::string& token, const std::string& context) const {
    char* end = nullptr;
    const double v = std::strtod(token.c_str(), &end);
    if (!token.empty() && *end == '\0') return v;
    if (!lib_) throw ConfigError(context + ": '" + token + "' is not a number");
    return lib_->constant(token, context);
}

Config Config::load(const std::string& path) {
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

const Section& Config::get(const std::string& type, const std::string& name) const {
    const Section* found = nullptr;
    for (const auto& s : sections_) {
        if (s.type != type || (!name.empty() && s.name != name)) continue;
        if (found) throw ConfigError(s.where() + " is defined twice");
        found = &s;
    }
    if (!found) throw ConfigError("scene file: missing section [" + type + (name.empty() ? "" : " " + name) + "]");
    return *found;
}

std::vector<const Section*> Config::all(const std::string& type) const {
    std::vector<const Section*> out;
    for (const auto& s : sections_)
        if (s.type == type) out.push_back(&s);
    return out;
}

void Config::report_unused(std::ostream& out, const std::set<std::string>& known_types) const {
    for (const auto& s : sections_) {
        if (!known_types.count(s.type)) {
            out << "warning: " << s.where() << " unknown section type (ignored)\n";
            continue;
        }
        s.report_unused(out);
    }
}

void Config::build_library() {
    auto lib = std::make_shared<expr::Library>();
    for (const Section* s : all("variables")) {
        for (const auto& key : s->keys()) lib->define_variable(key, s->text(key), s->where_of(key));
    }
    for (const Section* s : all("curve")) {
        if (s->name.empty()) throw ConfigError(s->where() + " a curve needs a name: [curve my_name]");
        lib->define_curve(s->name, s->row_tokens(), s->where());
    }
    for (const Section* s : all("image")) {
        if (s->name.empty()) throw ConfigError(s->where() + " an image needs a name: [image my_name]");
        // The path is relative to the folder of the scene file.
        const auto path = std::filesystem::path(s->file).parent_path() / s->text("file");
        const bool photo = s->choice("values", {"color", "plain"}, "color") == "color";
        lib->define_image(s->name, std::make_shared<PngImage>(PngImage::load(path.string(), s->where_of("file"), photo)),
                          s->where());
    }
    for (const Section* s : all("function")) {
        if (s->name.empty()) throw ConfigError(s->where() + " a function needs a name: [function my_name]");
        const std::vector<std::string> params = s->has("args") ? s->words("args") : std::vector<std::string>{};
        lib->define_function(s->name, params, s->lets(), s->text("value"), s->where_of("value"));
    }
    library_ = lib;
    for (auto& s : sections_) s.set_library(library_);
}

std::string Config::trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r");
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(" \t\r") - b + 1);
}

void Section::fail(const std::string& key, const std::string& message) const {
    throw ConfigError(where_of(key) + " '" + key + "' " + message);
}

namespace {
std::string shown(double v) {
    std::ostringstream out;
    out << v;
    return out.str();
}
}  // namespace

double Section::positive(const std::string& key) const {
    const double v = number(key);
    if (!(v > 0)) fail(key, "must be positive");
    return v;
}

double Section::positive(const std::string& key, double fallback) const {
    return has(key) ? positive(key) : fallback;
}

double Section::non_negative(const std::string& key) const {
    const double v = number(key);
    if (!(v >= 0)) fail(key, "cannot be negative");
    return v;
}

double Section::non_negative(const std::string& key, double fallback) const {
    return has(key) ? non_negative(key) : fallback;
}

double Section::between(const std::string& key, double low, double high, double fallback) const {
    if (!has(key)) return fallback;
    const double v = number(key);
    if (!(v >= low && v <= high)) fail(key, "must be between " + shown(low) + " and " + shown(high));
    return v;
}

int Section::integer_between(const std::string& key, int low, int high, int fallback) const {
    if (!has(key)) return fallback;
    const int v = integer(key);
    if (v < low || v > high) fail(key, "must be between " + std::to_string(low) + " and " + std::to_string(high));
    return v;
}

std::string Section::choice(const std::string& key, std::initializer_list<const char*> choices,
                            const std::string& fallback) const {
    if (!has(key)) return fallback;
    const std::string v = text(key);
    std::string list;
    for (const char* c : choices) {
        if (v == c) return v;
        list += (list.empty() ? "" : (c == *(choices.end() - 1) ? " or " : ", ")) + std::string(c);
    }
    fail(key, "must be " + list);
}

void Section::repeated(const std::function<void()>& build, int max_count) const {
    if (!has("repeat")) {
        build();
        return;
    }
    const auto words = this->words("repeat");
    const std::string where = where_of("repeat");
    if (words.size() != 2) throw ConfigError(where + " 'repeat' expects a name and a count, e.g. repeat = k 5");
    const double count = lib_->constant(words[1], where);
    if (!(count >= 1 && count <= max_count) || count != std::floor(count))
        throw ConfigError(where + " the count of 'repeat' must be a whole number, at least 1");
    for (int k = 0; k < static_cast<int>(count); ++k) {
        lib_->set_loop_variable(words[0], k, where);
        build();
    }
    lib_->clear_loop_variable(words[0]);
}
