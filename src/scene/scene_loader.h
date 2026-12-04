#pragma once

// Builds the scene geometry from the scene file. Nothing here is specific to a car:
// every object (plane, box, ellipsoid, torus, cylinder, parametric surface) and every
// region (zone that changes the material or cuts a hole) is described in the file.

#include <cmath>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "scene/config.h"
#include "scene/expr.h"
#include "geometry/material.h"
#include "geometry/mesh.h"
#include "geometry/mesh_builders.h"

// Section types understood by the program (others are reported as warnings).
inline const std::set<std::string> kKnownSectionTypes{
    "render", "camera", "sky",   "lighting", "variables", "curve", "function", "material",
    "region", "copies", "light", "plane", "box",      "ellipsoid", "torus", "cylinder", "surface",
    "motion", "fog"};

Material load_material(const Section& s, const std::shared_ptr<const expr::Library>& lib);

// A [motion] section: what the objects and lights that name it ("motion = name") do while
// the picture is taken.
struct MotionSpec {
    Vec3 shift{0, 0, 0};  // "shift = dx dy dz": distance covered during the exposure
    double spin = 0;      // "spin = degrees": turn during the exposure (stored in radians)...
    Vec3 axis{0, 0, 1};   // ...around this axis, through the origin of each copy of the object
};

std::optional<MotionSpec> motion_of(const Config& config, const Section& s);

struct BuiltScene {
    Scene shapes;
    std::size_t triangles = 0;
};

BuiltScene build_scene(const Config& config);
