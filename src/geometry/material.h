#pragma once

#include <functional>

#include "core/vec3.h"

// Surface appearance of an object. The values come from the [material] sections
// of the scene file.
struct Material {
    enum class Type {
        Diffuse,    // matte surface
        Metal,      // mirror, tinted by the color, optionally blurred
        Glass,      // solid glass: bends light (thick objects)
        ThinGlass,  // window pane: light goes straight through, tinted, plus a reflection
        Paint,      // colored base under a glossy varnish (car paint, polished floor)
        Light       // self-lit surface: always shows its color
    };

    Type type{Type::Diffuse};
    Color albedo{0.8, 0.8, 0.8};  // base color (tint for metal and glass, emitted light for Light)
    double roughness{0.0};        // Metal / Paint: 0 = sharp reflection, 1 = very blurry (frosted)
    double ior{1.5};              // Glass: index of refraction (1.5 = glass, 1.33 = water)
    double shine{0.0};            // Paint: share of reflection when seen face-on
    double fresnel{1.0};          // Paint: how much the reflection grows at grazing angles (0..1)
    double specular{0.0};         // Diffuse / Paint: strength of the sun highlight
    double specular_power{40.0};  // Diffuse / Paint: the larger, the smaller and sharper the highlight

    // Metallic paint (Diffuse / Paint): tiny tilted flakes that sparkle in the sun.
    double flakes{0.0};           // strength of the sparkle (0 = none)
    double flake_size{0.002};     // size of one flake, in meters
    double flake_spread{0.3};     // how much the flakes are tilted (0 = all flat)
    double flake_power{80.0};     // the larger, the smaller and sharper each sparkle
    Color flake_color{1, 1, 1};

    // Optional texture: multiplies the color, depending on the position.
    std::function<double(const Point3&)> texture;

    // Optional photo: multiplies the color by the color of a picture laid on the object.
    std::function<Color(const Point3&)> photo;

    // Optional relief: height (in meters) of the surface around each point. Only the
    // lighting changes (the shape itself does not move), which is enough for small
    // details: grain, ripples of a varnish, grooves.
    std::function<double(const Point3&)> bump;
    double bump_step{0.0002};     // distance used to measure the slope of the relief

    Color color_at(const Point3& p) const {
        Color c = texture ? texture(p) * albedo : albedo;
        if (photo) c = c * photo(p);
        return c;
    }

    // Normal n tilted by the relief around the point p, for a ray arriving along `dir`.
    Vec3 bumped_normal(const Point3& p, const Vec3& n, const Vec3& dir) const {
        const double e = bump_step, h = bump(p);
        Vec3 slope{(bump(p + Vec3{e, 0, 0}) - h) / e, (bump(p + Vec3{0, e, 0}) - h) / e,
                   (bump(p + Vec3{0, 0, e}) - h) / e};
        slope = slope - dot(slope, n) * n;  // keep only the slope along the surface
        const Vec3 tilted = n - slope;
        if (!(tilted.length_squared() > 1e-12)) return n;
        const Vec3 b = unit_vector(tilted);
        return dot(b, dir) < 0 ? b : n;  // never tilted away from the viewer
    }

    // Glass and lights do not block the light of the sun.
    bool lets_light_through() const {
        return type == Type::Glass || type == Type::ThinGlass || type == Type::Light;
    }
};
