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

inline Material load_material(const Section& s, const std::shared_ptr<const expr::Library>& lib) {
    Material m;
    const std::string type = s.text("type");
    m.albedo = s.vec3("color");
    if (type == "diffuse") {
        m.type = Material::Type::Diffuse;
    } else if (type == "metal") {
        m.type = Material::Type::Metal;
        m.fuzz = s.number("fuzz", 0.0);
    } else if (type == "glass") {
        m.type = Material::Type::Glass;
        m.ior = s.number("ior", 1.5);
    } else if (type == "thin_glass") {
        m.type = Material::Type::ThinGlass;
        m.ior = s.number("ior", 1.5);
    } else if (type == "paint") {
        m.type = Material::Type::Paint;
        m.shine = s.number("shine");
        m.fuzz = s.number("fuzz", 0.0);
        m.fresnel = s.number("fresnel", 1.0);
    } else if (type == "light") {
        m.type = Material::Type::Light;
    } else {
        throw ConfigError(s.where_of("type") + " unknown material type '" + type +
                          "' (diffuse, metal, glass, thin_glass, paint, light)");
    }
    if (m.type == Material::Type::Diffuse || m.type == Material::Type::Paint) {
        m.specular = s.number("specular", 0.0);
        m.specular_power = s.number("specular_power", 40.0);
        m.flakes = s.number("flakes", 0.0);
        m.flake_size = s.number("flake_size", 0.002);
        m.flake_spread = s.number("flake_spread", 0.3);
        m.flake_power = s.number("flake_power", 80.0);
        if (s.has("flake_color")) m.flake_color = s.vec3("flake_color");
        if (m.flake_size <= 0) throw ConfigError(s.where_of("flake_size") + " 'flake_size' must be positive");
    }

    // Formulas of x, y, z (position), with the "let" values of the section.
    if (s.has("texture") || s.has("bump")) {
        const auto block = lib->make_block({"x", "y", "z"}, s.lets());
        auto formula = [&](const std::string& key) {
            const auto program = lib->compile(s.text(key), block.names, s.where_of(key));
            return [lib, block, program](const Point3& p) {
                double slots[expr::kMaxSlots];
                slots[0] = p.x;
                slots[1] = p.y;
                slots[2] = p.z;
                lib->run_block(block, slots);
                return lib->run(program, slots);
            };
        };
        if (s.has("texture")) m.texture = formula("texture");
        if (s.has("bump")) {
            m.bump = formula("bump");
            m.bump_step = s.number("bump_step", 0.0002);
            if (m.bump_step <= 0) throw ConfigError(s.where_of("bump_step") + " 'bump_step' must be positive");
        }
    }
    return m;
}

// A [motion] section: what the objects and lights that name it ("motion = name") do while
// the picture is taken.
struct MotionSpec {
    Vec3 shift{0, 0, 0};  // "shift = dx dy dz": distance covered during the exposure
    double spin = 0;      // "spin = degrees": turn during the exposure (stored in radians)...
    Vec3 axis{0, 0, 1};   // ...around this axis, through the origin of each copy of the object
};

inline std::optional<MotionSpec> motion_of(const Config& config, const Section& s) {
    if (!s.has("motion")) return std::nullopt;
    const std::string name = s.text("motion");
    const Section* found = nullptr;
    for (const Section* m : config.all("motion"))
        if (m->name == name) found = m;
    if (!found) throw ConfigError(s.where_of("motion") + " unknown motion '" + name + "'");
    MotionSpec spec;
    if (found->has("shift")) spec.shift = found->vec3("shift");
    if (found->has("spin")) spec.spin = found->number("spin") * std::numbers::pi / 180.0;
    if (found->has("spin_axis")) {
        spec.axis = found->vec3("spin_axis");
        if (!(spec.axis.length_squared() > 1e-12))
            throw ConfigError(found->where_of("spin_axis") + " 'spin_axis' cannot be 0 0 0");
        spec.axis = unit_vector(spec.axis);
    }
    return spec;
}

struct BuiltScene {
    Scene shapes;
    std::size_t triangles = 0;
};

class SceneBuilder {
public:
    explicit SceneBuilder(const Config& config) : config_(config), lib_(config.shared_library()) {
        for (const Section* s : config.all("material")) {
            if (s->name.empty()) throw ConfigError(s->where() + " a material needs a name: [material my_name]");
            if (materials_.count(s->name)) throw ConfigError(s->where() + " material defined twice");
            materials_[s->name] = static_cast<int>(material_list_.size());
            material_list_.push_back(load_material(*s, lib_));
        }
        new_part("", {});  // everything that stands still
    }

    // The finished scene: one mesh for what stands still, one per group of objects moving together.
    BuiltScene finish() {
        BuiltScene out;
        for (Part& part : parts_) {
            if (part.mesh->triangle_count() == 0) continue;
            out.triangles += part.mesh->triangle_count();
            part.mesh->finalize();
            if (part.moving) out.shapes.push_back(std::make_unique<Moving>(std::move(part.mesh), part.motion));
            else out.shapes.push_back(std::move(part.mesh));
        }
        parts_.clear();
        return out;
    }

    // Adds every object, in file order.
    void build() {
        for (const Section& s : config_.sections()) {
            if (s.type == "plane") add_plane(s);
            else if (s.type == "box") repeated(s, [&] { add_box_object(s); });
            else if (s.type == "ellipsoid") repeated(s, [&] { add_ellipsoid_object(s); });
            else if (s.type == "torus") repeated(s, [&] { add_torus_object(s); });
            else if (s.type == "cylinder") repeated(s, [&] { add_cylinder_object(s); });
            else if (s.type == "surface") repeated(s, [&] { add_surface(s); });
        }
    }

private:
    struct Part {
        std::unique_ptr<Mesh> mesh;
        Motion motion;
        bool moving = false;
    };

    Mesh& new_part(const std::string& key, const std::optional<Motion>& motion) {
        Part part;
        part.mesh = std::make_unique<Mesh>();
        for (const Material& m : material_list_) part.mesh->add_material(m);  // same numbers in every mesh
        if (motion) {
            part.motion = *motion;
            part.moving = true;
        }
        part_of_[key] = parts_.size();
        parts_.push_back(std::move(part));
        return *parts_.back().mesh;
    }

    // Mesh receiving the copy `at` of the object: objects that move together share one.
    Mesh& target(const Section& s, const Transform& at) {
        const auto spec = motion_of(config_, s);
        if (!spec) return *parts_[0].mesh;
        std::string key = s.text("motion");
        Motion motion;
        motion.shift = spec->shift;
        if (spec->spin != 0) {  // turns around its own copy: one mesh per copy
            std::ostringstream id;
            id << '@' << at.offset.x << ',' << at.offset.y << ',' << at.offset.z << ',' << at.yaw << ','
               << at.mirrored;
            key += id.str();
            motion.angle = spec->spin;
            motion.center = at.offset;
            // Seen in a mirror, a wheel still rolls the same way.
            motion.axis = (at.mirrored ? -1.0 : 1.0) * at.direction_to_world(spec->axis);
        }
        if (const auto it = part_of_.find(key); it != part_of_.end()) return *parts_[it->second].mesh;
        return new_part(key, motion);
    }

    struct Region {
        expr::Library::Block block;  // parameters x, y, z, then the region's "let" values
        expr::Program when;
        int material;  // -1 = hole
    };
    using Regions = std::vector<Region>;

    int material(const Section& s, const std::string& key) const {
        const std::string name = s.text(key);
        const auto it = materials_.find(name);
        if (it == materials_.end()) throw ConfigError(s.where_of(key) + " unknown material '" + name + "'");
        return it->second;
    }

    // "repeat = name count": builds the object `count` times, the variable `name`
    // taking the values 0, 1, 2... in the formulas of the object.
    template <class Build>
    void repeated(const Section& s, Build&& build) {
        if (!s.has("repeat")) {
            build();
            return;
        }
        const auto words = s.words("repeat");
        const std::string where = s.where_of("repeat");
        if (words.size() != 2) throw ConfigError(where + " 'repeat' expects a name and a count, e.g. repeat = k 5");
        const double count = lib_->constant(words[1], where);
        if (!(count >= 1 && count <= 100000) || count != std::floor(count))
            throw ConfigError(where + " the count of 'repeat' must be a whole number, at least 1");
        for (int k = 0; k < static_cast<int>(count); ++k) {
            lib_->set_loop_variable(words[0], k, where);
            build();
        }
        lib_->clear_loop_variable(words[0]);
    }

    // Copies of the object: one per row "x y z [angle [mirror]]", read in the object itself
    // or in the [copies] section named by "copies = name" (default: one copy at the origin).
    // "mirror = yes" adds the mirror image (z -> -z) of every copy.
    std::vector<Transform> placements(const Section& s) const {
        const Section* source = &s;
        if (s.has("copies")) {
            const std::string name = s.text("copies");
            source = nullptr;
            for (const Section* c : config_.all("copies"))
                if (c->name == name) source = c;
            if (!source) throw ConfigError(s.where_of("copies") + " unknown list of copies '" + name + "'");
        }
        std::vector<Transform> out;
        for (const auto& row : source->row_tokens()) {
            const std::string where = source->where();
            if (row.size() < 3 || row.size() > 5 || (row.size() == 5 && row[4] != "mirror"))
                throw ConfigError(where + " each copy must be 'x y z', 'x y z angle' or 'x y z angle mirror'");
            auto value = [&](std::size_t i) { return lib_->constant(row[i], where); };
            const double yaw = row.size() > 3 ? value(3) * std::numbers::pi / 180.0 : 0.0;
            out.push_back(Transform::make({value(0), value(1), value(2)}, yaw, row.size() == 5));
        }
        if (out.empty()) out.push_back({});
        const bool mirror = s.flag("mirror", false) || (source != &s && source->flag("mirror", false));
        if (mirror) {
            const std::size_t n = out.size();
            for (std::size_t i = 0; i < n; ++i) out.push_back(out[i].mirror_image());
        }
        return out;
    }

    const Region& region(const Section& owner, const std::string& name) {
        if (const auto it = regions_.find(name); it != regions_.end()) return it->second;
        const Section* s = nullptr;
        for (const Section* r : config_.all("region"))
            if (r->name == name) s = r;
        if (!s) throw ConfigError(owner.where_of("regions") + " unknown region '" + name + "'");

        // A region is shared by several objects: it does not see the "repeat" variables.
        Region r = lib_->without_loop_variables([&] {
            Region made;
            made.block = lib_->make_block({"x", "y", "z"}, s->lets());
            made.when = lib_->compile(s->text("when"), made.block.names, s->where_of("when"));
            return made;
        });
        r.material = s->text("material") == "hole" ? -1 : material(*s, "material");
        return regions_.emplace(name, std::move(r)).first->second;
    }

    // Shader applying the object's regions, in order; the first one that matches wins.
    // The regions see the point as it was before the copy was moved, turned or mirrored.
    int shader(Mesh& mesh, const Section& s, const Transform& at) {
        if (!s.has("regions")) return -1;
        auto list = std::make_shared<Regions>();
        for (const auto& name : s.words("regions")) list->push_back(region(s, name));
        const int fallback = material(s, "material");
        return mesh.add_shader([lib = lib_, list, fallback, at](const Point3& p) {
            const Point3 q = at.to_local(p);
            double slots[expr::kMaxSlots];
            for (const Region& r : *list) {
                slots[0] = q.x;
                slots[1] = q.y;
                slots[2] = q.z;
                lib->run_block(r.block, slots);
                if (lib->run(r.when, slots) != 0) return r.material;
            }
            return fallback;
        });
    }

    void add_plane(const Section& s) {
        Mesh& mesh = target(s, {});
        add_plane_y(mesh, s.number("y"), s.number("half_size"), material(s, "material"), shader(mesh, s, {}));
    }

    void add_box_object(const Section& s) {
        for (const Transform& at : placements(s)) {
            Mesh& mesh = target(s, at);
            add_box(mesh, s.vec3("min"), s.vec3("max"), at, material(s, "material"), shader(mesh, s, at));
        }
    }

    void add_ellipsoid_object(const Section& s) {
        for (const Transform& at : placements(s)) {
            Mesh& mesh = target(s, at);
            add_ellipsoid(mesh, s.vec3("center"), s.vec3("radii"), at, material(s, "material"), shader(mesh, s, at),
                          s.integer("segments", 24), s.integer("stacks", 12));
        }
    }

    void add_torus_object(const Section& s) {
        for (const Transform& at : placements(s)) {
            Mesh& mesh = target(s, at);
            add_torus(mesh, s.vec3("center"), unit_vector(s.vec3("axis_u")), unit_vector(s.vec3("axis_v")),
                      s.number("major_radius"), s.number("minor_radius"), at, material(s, "material"), shader(mesh, s, at),
                      s.integer("segments", 48), s.integer("tube_segments", 12));
        }
    }

    void add_cylinder_object(const Section& s) {
        for (const Transform& at : placements(s)) {
            Mesh& mesh = target(s, at);
            add_cylinder(mesh, s.vec3("from"), s.vec3("to"), s.number("radius"), at, material(s, "material"),
                         shader(mesh, s, at), s.integer("segments", 64));
        }
    }

    // Parametric surface: x, y, z are formulas of u and v.
    void add_surface(const Section& s) {
        const auto u = s.numbers("u", 3), v = s.numbers("v", 3);  // from, to, count
        const int nu = static_cast<int>(u[2]), nv = static_cast<int>(v[2]);
        if (nu < 2 || nv < 2) throw ConfigError(s.where() + " 'u' and 'v' need a count of at least 2");
        const bool wrap_u = s.flag("wrap_u", false), wrap_v = s.flag("wrap_v", false);

        const auto block = lib_->make_block({"u", "v"}, s.lets());
        const auto px = lib_->compile(s.text("x"), block.names, s.where_of("x"));
        const auto py = lib_->compile(s.text("y"), block.names, s.where_of("y"));
        const auto pz = lib_->compile(s.text("z"), block.names, s.where_of("z"));

        Grid points(nu, std::vector<Point3>(nv));
        double slots[expr::kMaxSlots];
        for (int i = 0; i < nu; ++i) {
            for (int j = 0; j < nv; ++j) {
                // Without wrapping, the last sample lands exactly on "to".
                slots[0] = u[0] + (u[1] - u[0]) * i / (wrap_u ? nu : nu - 1);
                slots[1] = v[0] + (v[1] - v[0]) * j / (wrap_v ? nv : nv - 1);
                lib_->run_block(block, slots);
                points[i][j] = {lib_->run(px, slots), lib_->run(py, slots), lib_->run(pz, slots)};
            }
        }

        const bool smooth = s.flag("smooth", true);
        for (const Transform& at : placements(s)) {
            Mesh& mesh = target(s, at);
            add_grid(mesh, points, at, wrap_u, wrap_v, material(s, "material"), smooth, shader(mesh, s, at));
        }
    }

    const Config& config_;
    std::shared_ptr<const expr::Library> lib_;
    std::vector<Material> material_list_;
    std::map<std::string, int> materials_;
    std::vector<Part> parts_;
    std::map<std::string, std::size_t> part_of_;
    std::map<std::string, Region> regions_;
};

inline BuiltScene build_scene(const Config& config) {
    SceneBuilder builder(config);
    builder.build();
    return builder.finish();
}
