#pragma once

// Shared helpers for the unit tests.

#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>

#include "scene/config.h"

// Loads a scene description given as text (written to a temporary file, since the
// loader reads files).
inline Config load_text(const std::string& text) {
    static std::atomic<int> counter{0};
    const auto path = std::filesystem::temp_directory_path() /
                      ("raytracing_test_" + std::to_string(counter++) + ".txt");
    {
        std::ofstream out(path);
        out << text;
    }
    struct Remove {
        std::filesystem::path p;
        ~Remove() { std::filesystem::remove(p); }
    } cleanup{path};
    return Config::load(path.string());
}

// Value of a formula, with the names defined in `scene`.
inline double eval(const std::string& formula, const std::string& scene = "[render]\n") {
    return load_text(scene).library().constant(formula, "test");
}
