#pragma once

// From light values to displayable values: film response curve and gamma.

#include <algorithm>
#include <cmath>

// Film-like response: keeps the detail of very bright areas instead of clipping them.
inline double filmic(double c) {
    c = std::max(0.0, c);
    return std::clamp(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
}

// Light value 0..1 -> 0..255 with gamma correction (what screens expect).
inline unsigned char to_byte(double c) {
    return static_cast<unsigned char>(255.999 * std::pow(std::clamp(c, 0.0, 1.0), 1.0 / 2.2));
}
