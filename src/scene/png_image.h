#pragma once

// Reader for PNG images, used for the photo textures of the materials. Written here
// like the rest of the engine: it unpacks the "deflate" compression itself.
//
// Read: 8 or 16 bits per value; grey, grey + alpha, color, color + alpha, or a palette
// of 256 colors. Not read: interlaced images and fewer than 8 bits per pixel.

#include <string>
#include <vector>

#include "core/picture.h"

struct PngImage : Picture {
    // `where`: place in the scene file, for the error messages.
    // `color`: the image is a photo meant for the eye (sRGB); its values are converted to
    // amounts of light. Otherwise they are kept as they are (heights, masks...).
    static PngImage load(const std::string& path, const std::string& where, bool color);

    // The same from the bytes of a file; throws std::runtime_error with the reason.
    static PngImage decode(const std::vector<unsigned char>& file, bool color);
};

// Unpacks data compressed with zlib ("deflate"), as found in PNG files.
std::vector<unsigned char> zlib_unpack(const unsigned char* data, std::size_t size);
