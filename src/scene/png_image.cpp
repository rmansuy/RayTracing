#include "scene/png_image.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "scene/expr.h"

namespace {

using Bytes = std::vector<unsigned char>;

[[noreturn]] void bad(const std::string& why) { throw std::runtime_error(why); }

// Reads the compressed data bit by bit, lowest bit of each byte first.
struct BitReader {
    const unsigned char* data;
    std::size_t size, next = 0;
    unsigned buffer = 0;
    int left = 0;

    unsigned bit() {
        if (left == 0) {
            if (next >= size) bad("the compressed data ends too early");
            buffer = data[next++];
            left = 8;
        }
        const unsigned b = buffer & 1;
        buffer >>= 1;
        --left;
        return b;
    }
    unsigned bits(int count) {
        unsigned value = 0;
        for (int i = 0; i < count; ++i) value |= bit() << i;
        return value;
    }
    unsigned char byte() {  // next whole byte (the bits left in the current one are dropped)
        left = 0;
        if (next >= size) bad("the compressed data ends too early");
        return data[next++];
    }
};

// Huffman code: the frequent symbols are written with few bits. It is fully described by
// the number of bits of each symbol (0 = unused symbol).
struct Huffman {
    static constexpr int kMaxBits = 15;
    int count[kMaxBits + 1] = {};  // number of symbols for each length
    std::vector<int> symbols;      // sorted by length, then by value

    Huffman(const unsigned char* lengths, int n) : symbols(n) {
        for (int i = 0; i < n; ++i) ++count[lengths[i]];
        count[0] = 0;
        int room = 1;  // codes still free at the current length
        for (int length = 1; length <= kMaxBits; ++length) {
            room = 2 * room - count[length];
            if (room < 0) bad("invalid Huffman code");
        }
        int start[kMaxBits + 2] = {};
        for (int length = 1; length <= kMaxBits; ++length) start[length + 1] = start[length] + count[length];
        for (int i = 0; i < n; ++i)
            if (lengths[i] != 0) symbols[start[lengths[i]]++] = i;
    }

    int read(BitReader& in) const {
        int code = 0, first = 0, index = 0;
        for (int length = 1; length <= kMaxBits; ++length) {
            code |= static_cast<int>(in.bit());
            if (code - count[length] < first) return symbols[index + (code - first)];
            index += count[length];
            first = (first + count[length]) << 1;
            code <<= 1;
        }
        bad("invalid Huffman code in the data");
    }
};

// One block of data written with the two given codes: plain bytes, and "copy `length`
// bytes found `distance` bytes back".
void unpack_block(BitReader& in, Bytes& out, const Huffman& literals, const Huffman& distances) {
    static const int length_base[] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const int length_extra[] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const int distance_base[] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                        193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const int distance_extra[] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                         6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    for (;;) {
        const int symbol = literals.read(in);
        if (symbol < 256) {
            out.push_back(static_cast<unsigned char>(symbol));
        } else if (symbol == 256) {
            return;
        } else {
            if (symbol > 285) bad("invalid length in the data");
            const int length = length_base[symbol - 257] + static_cast<int>(in.bits(length_extra[symbol - 257]));
            const int code = distances.read(in);
            if (code > 29) bad("invalid distance in the data");
            const std::size_t distance = distance_base[code] + in.bits(distance_extra[code]);
            if (distance > out.size()) bad("the data refers to bytes before its start");
            for (int i = 0; i < length; ++i) out.push_back(out[out.size() - distance]);
        }
    }
}

void unpack_fixed_block(BitReader& in, Bytes& out) {
    unsigned char lengths[288];
    for (int i = 0; i < 288; ++i) lengths[i] = i < 144 ? 8 : (i < 256 ? 9 : (i < 280 ? 7 : 8));
    unsigned char five[30];
    std::memset(five, 5, sizeof five);
    unpack_block(in, out, Huffman(lengths, 288), Huffman(five, 30));
}

// The block starts with the description of its own two codes (itself compressed).
void unpack_dynamic_block(BitReader& in, Bytes& out) {
    const int literal_count = static_cast<int>(in.bits(5)) + 257;
    const int distance_count = static_cast<int>(in.bits(5)) + 1;
    const int header_count = static_cast<int>(in.bits(4)) + 4;
    if (literal_count > 286 || distance_count > 30) bad("too many codes in a block");

    static const int order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    unsigned char header[19] = {};
    for (int i = 0; i < header_count; ++i) header[order[i]] = static_cast<unsigned char>(in.bits(3));
    const Huffman header_code(header, 19);

    unsigned char lengths[286 + 30] = {};
    for (int i = 0; i < literal_count + distance_count;) {
        const int symbol = header_code.read(in);
        if (symbol < 16) {
            lengths[i++] = static_cast<unsigned char>(symbol);
            continue;
        }
        unsigned char value = 0;
        int repeat;
        if (symbol == 16) {
            if (i == 0) bad("a block repeats a length before giving one");
            value = lengths[i - 1];
            repeat = 3 + static_cast<int>(in.bits(2));
        } else if (symbol == 17) {
            repeat = 3 + static_cast<int>(in.bits(3));
        } else {
            repeat = 11 + static_cast<int>(in.bits(7));
        }
        if (i + repeat > literal_count + distance_count) bad("too many lengths in a block");
        while (repeat-- > 0) lengths[i++] = value;
    }
    if (lengths[256] == 0) bad("a block has no end mark");
    unpack_block(in, out, Huffman(lengths, literal_count), Huffman(lengths + literal_count, distance_count));
}

std::uint32_t big_endian(const unsigned char* p) {
    return (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16) | (std::uint32_t{p[2]} << 8) | p[3];
}

// PNG stores, for each row, the differences with the pixels around (which compress
// better): this puts the true values back, in place. `step` = bytes per pixel.
void undo_row_filters(Bytes& data, std::size_t row_bytes, std::size_t rows, std::size_t step) {
    const Bytes zero(row_bytes, 0);
    for (std::size_t y = 0; y < rows; ++y) {
        unsigned char* row = &data[y * (row_bytes + 1)];
        const int filter = *row++;
        const unsigned char* above = y == 0 ? zero.data() : row - (row_bytes + 1);
        for (std::size_t i = 0; i < row_bytes; ++i) {
            const int left = i >= step ? row[i - step] : 0;
            const int up = above[i];
            const int up_left = i >= step ? above[i - step] : 0;
            int guess = 0;
            switch (filter) {
                case 0: break;
                case 1: guess = left; break;
                case 2: guess = up; break;
                case 3: guess = (left + up) / 2; break;
                case 4: {  // Paeth: the neighbour closest to left + up - up_left
                    const int p = left + up - up_left;
                    const int da = std::abs(p - left), db = std::abs(p - up), dc = std::abs(p - up_left);
                    guess = (da <= db && da <= dc) ? left : (db <= dc ? up : up_left);
                    break;
                }
                default: bad("unknown row filter");
            }
            row[i] = static_cast<unsigned char>(row[i] + guess);
        }
    }
}

float to_light(float v) {  // sRGB value -> amount of light
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

}  // namespace

std::vector<unsigned char> zlib_unpack(const unsigned char* data, std::size_t size) {
    if (size < 6) bad("the compressed data ends too early");
    if ((data[0] & 0x0f) != 8 || ((data[0] << 8) | data[1]) % 31 != 0 || (data[1] & 0x20))
        bad("unknown compression method");
    BitReader in{data + 2, size - 2};
    Bytes out;
    bool last;
    do {
        last = in.bit() != 0;
        const unsigned type = in.bits(2);
        if (type == 0) {  // stored as it is
            unsigned length = in.byte();
            length |= static_cast<unsigned>(in.byte()) << 8;
            unsigned check = in.byte();
            check |= static_cast<unsigned>(in.byte()) << 8;
            if ((length ^ check) != 0xffff) bad("damaged block of plain data");
            for (unsigned i = 0; i < length; ++i) out.push_back(in.byte());
        } else if (type == 1) {
            unpack_fixed_block(in, out);
        } else if (type == 2) {
            unpack_dynamic_block(in, out);
        } else {
            bad("unknown kind of block");
        }
    } while (!last);

    // The data ends with a checksum (Adler-32) of what was unpacked.
    std::uint32_t a = 1, b = 0;
    for (const unsigned char c : out) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    const unsigned char* tail = data + 2 + in.next;
    if (in.next + 4 > in.size || big_endian(tail) != ((b << 16) | a)) bad("wrong checksum: the file is damaged");
    return out;
}

PngImage PngImage::decode(const std::vector<unsigned char>& file, bool color) {
    static const unsigned char signature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    if (file.size() < 8 || std::memcmp(file.data(), signature, 8) != 0) bad("missing PNG signature");

    int depth = 0, kind = -1;
    PngImage image;
    Bytes packed, palette;
    bool ended = false;
    for (std::size_t at = 8; !ended;) {
        if (at + 12 > file.size()) bad("the file ends too early");
        const std::size_t length = big_endian(&file[at]);
        const std::string type(reinterpret_cast<const char*>(&file[at + 4]), 4);
        const unsigned char* body = &file[at + 8];
        if (length > file.size() - at - 12) bad("the file ends too early");
        if (type == "IHDR") {
            if (length != 13) bad("invalid header");
            const std::uint32_t w = big_endian(body), h = big_endian(body + 4);
            if (w == 0 || h == 0 || w > 16384 || h > 16384) bad("image size must be between 1 and 16384 pixels");
            image.width = static_cast<int>(w);
            image.height = static_cast<int>(h);
            depth = body[8];
            kind = body[9];
            if (body[12] != 0) bad("interlaced images are not supported: save it without interlacing");
            const bool known = kind == 0 || kind == 2 || kind == 3 || kind == 4 || kind == 6;
            if (!known || !(depth == 8 || (depth == 16 && kind != 3)))
                bad("only 8 or 16 bits per value are supported: save it as a standard 8-bit PNG");
        } else if (type == "PLTE") {
            palette.assign(body, body + length);
        } else if (type == "IDAT") {
            packed.insert(packed.end(), body, body + length);
        } else if (type == "IEND") {
            ended = true;
        }
        at += length + 12;
    }
    if (kind < 0) bad("missing header");

    const std::size_t channels = kind == 0 || kind == 3 ? 1 : (kind == 4 ? 2 : (kind == 2 ? 3 : 4));
    const std::size_t step = channels * depth / 8, row_bytes = step * image.width, rows = image.height;
    Bytes data = zlib_unpack(packed.data(), packed.size());
    if (data.size() != (row_bytes + 1) * rows) bad("the pixel data does not have the size of the image");
    undo_row_filters(data, row_bytes, rows, step);

    image.rgb.resize(static_cast<std::size_t>(image.width) * image.height * 3);
    float* out = image.rgb.data();
    for (std::size_t y = 0; y < rows; ++y) {
        const unsigned char* p = &data[y * (row_bytes + 1) + 1];
        for (int x = 0; x < image.width; ++x, p += step, out += 3) {
            // Value number c of the pixel, in 0..1 (16-bit values: highest byte first).
            auto value = [&](std::size_t c) {
                return depth == 8 ? p[c] / 255.0f : ((p[2 * c] << 8) | p[2 * c + 1]) / 65535.0f;
            };
            if (kind == 3) {
                if (3u * p[0] + 2 >= palette.size()) bad("a pixel uses a color missing from the palette");
                for (int c = 0; c < 3; ++c) out[c] = palette[3 * p[0] + c] / 255.0f;
            } else if (channels <= 2) {
                out[0] = out[1] = out[2] = value(0);
            } else {
                for (std::size_t c = 0; c < 3; ++c) out[c] = value(c);
            }
        }
    }
    if (color)
        for (float& v : image.rgb) v = to_light(v);
    return image;
}

PngImage PngImage::load(const std::string& path, const std::string& where, bool color) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw ConfigError(where + " cannot open the image '" + path + "'");
    const std::vector<unsigned char> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    try {
        return decode(file, color);
    } catch (const std::runtime_error& e) {
        throw ConfigError(where + " '" + path + "' is not a readable PNG image (" + e.what() + ")");
    }
}

Color PngImage::at(double u, double v) const {
    if (!(std::fabs(u) < 1e9 && std::fabs(v) < 1e9)) return {0, 0, 0};  // also rejects NaN
    // Pixel centers are at half-integers; the image wraps around.
    const double x = (u - std::floor(u)) * width - 0.5, y = (v - std::floor(v)) * height - 0.5;
    const double fx = std::floor(x), fy = std::floor(y);
    const double tx = x - fx, ty = y - fy;
    auto wrap = [](double i, int n) { return static_cast<std::size_t>((static_cast<int>(i) % n + n) % n); };
    const std::size_t x0 = wrap(fx, width), x1 = wrap(fx + 1, width), y0 = wrap(fy, height), y1 = wrap(fy + 1, height);
    auto pixel = [&](std::size_t px, std::size_t py) {
        const float* p = &rgb[(py * width + px) * 3];
        return Color{p[0], p[1], p[2]};
    };
    return (1 - ty) * ((1 - tx) * pixel(x0, y0) + tx * pixel(x1, y0)) + ty * ((1 - tx) * pixel(x0, y1) + tx * pixel(x1, y1));
}
