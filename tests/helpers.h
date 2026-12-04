#pragma once

// Shared helpers for the unit tests.

#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>

#include "scene/config.h"

// The sections every scene needs, with neutral values (black sky, no sun): objects,
// materials and lights are appended to it.
inline const std::string kMinimalScene =
    "[render]\nmax_depth = 8\nepsilon = 0.0001\n"
    "[camera]\nlook_from = 0 0 5\nlook_at = 0 0 0\nup = 0 1 0\nfov = 40\naperture = 0\nfocus_distance = 5\n"
    "[sky]\nred = 0\ngreen = 0\nblue = 0\nsun_direction = 0 1 0\nsun_color = 1 1 1\nsun_glow = 0\nsun_size = 3000\n"
    "[lighting]\nsun = 0\nbounces = 0\n";

// Loads a scene description given as text (written to a temporary file, since the
// loader reads files).
// `folder`: where the file is written (files named in the scene are relative to it).
inline Config load_text(const std::string& text,
                        const std::filesystem::path& folder = std::filesystem::temp_directory_path()) {
    static std::atomic<int> counter{0};
    const auto path = folder /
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
