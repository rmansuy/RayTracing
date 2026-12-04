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

    static HdrImage load(const std::string& path, const std::string& where) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw ConfigError(where + " cannot open the image '" + path + "'");
        auto fail = [&](const std::string& why) -> HdrImage {
            throw ConfigError(where + " '" + path + "' is not a readable .hdr image (" + why + ")");
        };

        std::string line;
        std::getline(in, line);
        if (line.rfind("#?", 0) != 0) return fail("missing #? signature");
        bool rgbe = true;
        while (std::getline(in, line) && !line.empty()) {
            if (line.rfind("FORMAT=", 0) == 0) rgbe = line == "FORMAT=32-bit_rle_rgbe";
        }
        if (!rgbe) return fail("only the RGBE format is supported");
        std::getline(in, line);
        char y_sign = 0, x_sign = 0;
        HdrImage img;
        if (std::sscanf(line.c_str(), "%cY %d %cX %d", &y_sign, &img.height, &x_sign, &img.width) != 4 ||
            y_sign != '-' || x_sign != '+' || img.width <= 0 || img.height <= 0)
            return fail("unsupported orientation or size '" + line + "'");

        const std::vector<unsigned char> data{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        std::size_t pos = 0;
        auto next = [&]() -> unsigned char {
            if (pos >= data.size()) fail("file too short");
            return data[pos++];
        };

        const int w = img.width;
        img.rgb.resize(static_cast<std::size_t>(w) * img.height * 3);
        std::vector<unsigned char> scan(static_cast<std::size_t>(w) * 4);
        for (int y = 0; y < img.height; ++y) {
            const bool compressed = w >= 8 && w < 32768 && pos + 4 <= data.size() && data[pos] == 2 &&
                                    data[pos + 1] == 2 && ((data[pos + 2] << 8) | data[pos + 3]) == w;
            if (compressed) {
                pos += 4;
                for (int channel = 0; channel < 4; ++channel) {
                    for (int x = 0; x < w;) {
                        int count = next();
                        if (count > 128) {  // run of the same value
                            count -= 128;
                            const unsigned char value = next();
                            if (x + count > w) fail("bad run length");
                            for (int i = 0; i < count; ++i) scan[(x++) * 4 + channel] = value;
                        } else {            // values copied as they are
                            if (count == 0 || x + count > w) fail("bad run length");
                            for (int i = 0; i < count; ++i) scan[(x++) * 4 + channel] = next();
                        }
                    }
                }
            } else {
                for (int i = 0; i < w * 4; ++i) scan[i] = next();
            }
            for (int x = 0; x < w; ++x) {
                const unsigned char* p = &scan[x * 4];
                const double scale = p[3] ? std::ldexp(1.0, p[3] - (128 + 8)) : 0.0;
                float* out = &img.rgb[(static_cast<std::size_t>(y) * w + x) * 3];
                for (int c = 0; c < 3; ++c) out[c] = static_cast<float>((p[c] + 0.5) * scale);
            }
        }
        return img;
    }
};
