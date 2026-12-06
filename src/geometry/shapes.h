#pragma once

#include <cmath>
#include <memory>
#include <optional>
#include <vector>

#include "core/ray.h"
#include "geometry/material.h"

struct Hit {
    double t;
    Point3 point;
    Vec3 normal;      // unit shading normal, always facing against the incoming ray
    bool front_face;  // true if the ray hit the outside of the surface
    const Material* material;
    Point3 local;     // the same point on the object at rest (differs from `point` on moving objects)
};

// Base class for every object in the scene.
struct Shape {
    virtual ~Shape() = default;

    // Closest hit of the ray between t_min and t_max.
    virtual std::optional<Hit> intersect(const Ray& r, double t_min, double t_max) const = 0;

    // Share of the light (per color) that gets through along the ray between t_min and
    // t_max: black if something opaque is in the way, tinted by the glass that is crossed.
    virtual Color transmittance(const Ray& r, double t_min, double t_max) const = 0;
};

using Scene = std::vector<std::unique_ptr<Shape>>;

// How an object moves while the picture is taken (motion blur): it slides by `shift`
// and turns by `angle` radians around the line through `center` along `axis`.
// At the time 0 (middle of the exposure) the object is where the scene file puts it.
struct Motion {
    Vec3 shift{0, 0, 0};
    double angle = 0;
    Vec3 axis{0, 0, 1};  // unit vector
    Point3 center{0, 0, 0};

    static Vec3 turned(const Vec3& v, const Vec3& axis, double angle) {
        const double c = std::cos(angle), s = std::sin(angle);
        return c * v + s * cross(axis, v) + ((1 - c) * dot(axis, v)) * axis;
    }
    // World (at the given time) -> object at rest, and back for directions.
    Vec3 direction_to_rest(const Vec3& v, double time) const {
        return angle == 0 ? v : turned(v, axis, -angle * time);
    }
    Vec3 direction_to_world(const Vec3& v, double time) const {
        return angle == 0 ? v : turned(v, axis, angle * time);
    }
    Point3 to_rest(const Point3& p, double time) const {
        const Point3 q = p - time * shift;
        return angle == 0 ? q : center + turned(q - center, axis, -angle * time);
    }
};

// A shape that moves during the exposure: every ray sees it where it is at the ray's time.
class Moving : public Shape {
public:
    Moving(std::unique_ptr<Shape> shape, const Motion& motion) : shape_(std::move(shape)), motion_(motion) {}

    std::optional<Hit> intersect(const Ray& r, double t_min, double t_max) const override {
        auto hit = shape_->intersect(at_rest(r), t_min, t_max);
        if (hit) {
            hit->point = r.at(hit->t);
            hit->normal = motion_.direction_to_world(hit->normal, r.time);
        }
        return hit;
    }

    Color transmittance(const Ray& r, double t_min, double t_max) const override {
        return shape_->transmittance(at_rest(r), t_min, t_max);
    }

private:
    Ray at_rest(const Ray& r) const {
        return {motion_.to_rest(r.origin, r.time), motion_.direction_to_rest(r.direction, r.time), r.time};
    }

    std::unique_ptr<Shape> shape_;
    Motion motion_;
};

// A shape that casts no shadow: light goes past it as if it were not there. For things
// so thin that their shadow would not be seen anyway (rain, wires), it saves testing
// them for every shadow.
class Shadowless : public Shape {
public:
    explicit Shadowless(std::unique_ptr<Shape> shape) : shape_(std::move(shape)) {}

    std::optional<Hit> intersect(const Ray& r, double t_min, double t_max) const override {
        return shape_->intersect(r, t_min, t_max);
    }

    Color transmittance(const Ray&, double, double) const override { return {1, 1, 1}; }

private:
    std::unique_ptr<Shape> shape_;
};
