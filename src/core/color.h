#pragma once

// Helpers on colors (light values per channel: red, green, blue).

#include <algorithm>

#include "core/vec3.h"

inline double brightest(const Color& c) { return std::max({c.x, c.y, c.z}); }

inline Color limited(const Color& c, double limit) {
    return {std::min(c.x, limit), std::min(c.y, limit), std::min(c.z, limit)};
}

// Perceived brightness of a color (Rec. 709 weights).
inline double luminance(const Color& c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }
