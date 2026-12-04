#pragma once

// Writes the finished picture (values 0..1) as a binary PPM file (P6).

#include <fstream>
#include <string>
#include <vector>

#include "core/pixel_grid.h"
#include "core/vec3.h"
#include "image/tone.h"

// Returns false if the file cannot be written.
bool write_ppm(const std::string& path, const Image& image);
