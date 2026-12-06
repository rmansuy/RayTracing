#include "image/ppm.h"

#include <fstream>
#include <string>
#include <vector>

#include "core/vec3.h"
#include "image/tone.h"

bool write_ppm(const std::string& path, const Image& image) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << image.width << ' ' << image.height << "\n255\n";
    for (const Color& c : image) {
        const unsigned char rgb[3] = {to_byte(c.x), to_byte(c.y), to_byte(c.z)};
        out.write(reinterpret_cast<const char*>(rgb), 3);
    }
    return static_cast<bool>(out);
}
