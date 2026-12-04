#pragma once

// A rectangle of values stored row by row: the pixels of an image, or anything known
// per pixel (what each pixel shows, how noisy it is...).

#include <cstddef>
#include <utility>
#include <vector>

#include "core/vec3.h"

template <class T>
struct PixelGrid {
    int width = 0, height = 0;
    std::vector<T> data;  // row by row, from the top left corner

    PixelGrid() = default;
    PixelGrid(int w, int h, const T& fill = T{})
        : width(w), height(h), data(static_cast<std::size_t>(w) * h, fill) {}

    std::size_t size() const { return data.size(); }
    bool empty() const { return data.empty(); }
    std::size_t index(int x, int y) const { return static_cast<std::size_t>(y) * width + x; }
    bool contains(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }

    T& at(int x, int y) { return data[index(x, y)]; }
    const T& at(int x, int y) const { return data[index(x, y)]; }
    T& operator[](std::size_t i) { return data[i]; }
    const T& operator[](std::size_t i) const { return data[i]; }

    auto begin() { return data.begin(); }
    auto end() { return data.end(); }
    auto begin() const { return data.begin(); }
    auto end() const { return data.end(); }
};

using Image = PixelGrid<Color>;
