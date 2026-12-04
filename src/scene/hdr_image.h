#pragma once

// Reader for Radiance HDR images (.hdr), the usual format of panoramic sky photos.
// Pixels keep their true brightness (well above 1 for the sun and bright clouds).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "scene/expr.h"  // ConfigError

struct HdrImage {
    int width = 0, height = 0;
    std::vector<float> rgb;  // width * height * 3 values, row by row from the top

    static HdrImage load(const std::string& path, const std::string& where);
};
