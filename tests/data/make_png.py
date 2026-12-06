#!/usr/bin/env python3
"""Writes the small PNG files read by tests/test_png.cpp (run from the repository root).

Every file holds the same picture (13 x 9 pixels, but for one larger file), whose values follow a formula that the test
knows too. The files differ by their pixel format and by the way they are compressed, so
that every branch of the reader is used. Each row uses a different PNG row filter.
"""
import struct
import zlib

W, H = 13, 9


def value(x, y, c, depth):
    if W > 13:  # the large file: a few values, some much more frequent than others
        h = (x * 374761393 + y * 668265263 + c * 2147483647) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((h >> 24) % 7) * (1 + (h >> 16) % 5)
    return (x * 7 + y * 13 + c * 29) % 256 if depth == 8 else (x * 1237 + y * 4099 + c * 977) % 65536


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def filtered(rows, step):
    out = bytearray()
    previous = bytes(len(rows[0]))
    for y, row in enumerate(rows):
        kind = y % 5
        out.append(kind)
        for i, v in enumerate(row):
            left = row[i - step] if i >= step else 0
            up = previous[i]
            up_left = previous[i - step] if i >= step else 0
            guess = [0, left, up, (left + up) // 2, paeth(left, up, up_left)][kind]
            out.append((v - guess) % 256)
        previous = row
    return bytes(out)


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def pack(data, how):
    if how == "stored":
        return zlib.compress(data, 0)
    if how == "fixed":
        c = zlib.compressobj(9, zlib.DEFLATED, 15, 9, zlib.Z_FIXED)
        return c.compress(data) + c.flush()
    return zlib.compress(data, 9)


def write(name, kind, depth, how, interlace=0, split=False, size=(13, 9)):
    global W, H
    W, H = size
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[kind]
    rows = []
    for y in range(H):
        row = bytearray()
        for x in range(W):
            for c in range(channels):
                if kind == 3:
                    row.append((x + y * W) % 256)
                elif depth == 8:
                    row.append(value(x, y, c, 8))
                else:
                    row += struct.pack(">H", value(x, y, c, 16))
        rows.append(bytes(row))
    packed = pack(filtered(rows, channels * depth // 8), how)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, depth, kind, 0, 0, interlace))
    out += chunk(b"tEXt", b"Comment\0written by make_png.py")
    if kind == 3:
        out += chunk(b"PLTE", bytes(v for i in range(W * H) for v in (i * 3 % 256, i * 5 % 256, i * 7 % 256)))
    if split:  # the pixel data may be cut into several chunks
        half = len(packed) // 2
        out += chunk(b"IDAT", packed[:half]) + chunk(b"IDAT", packed[half:])
    else:
        out += chunk(b"IDAT", packed)
    out += chunk(b"IEND", b"")
    with open("tests/data/" + name + ".png", "wb") as f:
        f.write(out)


write("grey8", 0, 8, "dynamic")
write("grey16", 0, 16, "fixed")
write("grey_alpha8", 4, 8, "stored")
write("rgb8", 2, 8, "dynamic", split=True)
write("rgb16", 2, 16, "dynamic")
write("rgba8", 6, 8, "fixed")
write("rgba16", 6, 16, "stored")
write("palette8", 3, 8, "dynamic")
write("interlaced", 2, 8, "dynamic", interlace=1)
write("large", 2, 8, "dynamic", size=(96, 80))  # long enough for the data to repeat far back
