#pragma once

#include <memory>
#include <vector>

#include "core/formula.h"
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

    // Optional formulas of the position x, y, z on the object (programs for the small
    // machine of core/formula.h; an empty one means "none").
    expr::Procedure texture;   // multiplies the color
    expr::Procedure bump;      // relief: height (in meters) of the surface around each point.
                               // Only the lighting changes (the shape itself does not move),
                               // which is enough for small details: grain, ripples, grooves.
    double bump_step{0.0002};  // distance used to measure the slope of the relief
    // Optional photo laid on the object: its colors multiply the color.
    int photo{-1};             // number of the picture in the tables, or -1
    expr::Procedure photo_at;  // where to read it: gives u, v

    // Values of the formula at the point p.
    static const double* evaluate(const expr::Procedure& f, const Point3& p, const expr::Tables& tables, double* slots) {
        slots[0] = p.x;
        slots[1] = p.y;
        slots[2] = p.z;
        expr::run(f.program, tables, slots);
        return slots + f.results;
    }

    Color color_at(const Point3& p, const expr::Tables& tables) const {
        double slots[expr::kMaxSlots];
        Color c = texture ? *evaluate(texture, p, tables, slots) * albedo : albedo;
        if (photo >= 0) {
            const double* at = evaluate(photo_at, p, tables, slots);
            c = c * tables.images[photo].at(at[0], at[1]);
        }
        return c;
    }

    // Normal n tilted by the relief around the point p, for a ray arriving along `dir`.
    Vec3 bumped_normal(const Point3& p, const Vec3& n, const Vec3& dir, const expr::Tables& tables) const {
        double slots[expr::kMaxSlots];
        auto height = [&](const Point3& q) { return *evaluate(bump, q, tables, slots); };
        const double e = bump_step, h = height(p);
        Vec3 slope{(height(p + Vec3{e, 0, 0}) - h) / e, (height(p + Vec3{0, e, 0}) - h) / e,
                   (height(p + Vec3{0, 0, e}) - h) / e};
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

// Part of an object where a formula of the position holds: it gets another material, or
// becomes a hole. The formula gives a number, 0 meaning "not here".
struct Region {
    expr::Procedure when;
    int material = -1;  // number of the material, or -1 for a hole
};

// Every material of a scene, with the regions and the tables (curves, pictures) their
// formulas read. Objects name materials and regions by their number here.
struct Materials {
    std::vector<Material> list;
    std::vector<Region> regions;
    std::shared_ptr<const expr::Tables> tables = std::make_shared<expr::Tables>();

    const Material& operator[](int i) const { return list[i]; }
};
