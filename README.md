# RayTracing

A ray tracer written from scratch in C++20, with no dependencies (only the unit tests use Catch2, bundled in the repository), that renders a sports car on a wet track on a rainy night: street lamps in the fog, a driver at the wheel, motion blur and a photographic look.

![Night render: black sports car in the rain on a wet track, street lamps in the fog, lights reflected on the road, motion blur](docs/night_render.jpg)

What makes the project unusual: **everything that is drawn is described in a text file**. The car, the scenery, the sky, the lights, the materials and the camera all live in [`data/scene.txt`](data/scene.txt), written as formulas. The program itself only contains a generic engine: ray computation, materials and basic shapes.

## What is ray tracing?

A digital camera records, for every pixel, the light that reaches the sensor from one direction. Ray tracing computes that light by following the path backwards, from the camera into the scene:

1. **Camera rays.** For each pixel, a ray leaves the camera and goes through that pixel. The renderer finds the first object it hits (the *intersection*). With hundreds of rays per pixel, each slightly offset, edges are smooth and effects such as depth of field and motion blur appear naturally.
2. **Shading.** At the hit point, the material decides what happens to the light:
   - a **matte** surface (asphalt, tyre, fabric) scatters light in every direction: the renderer sends *shadow rays* towards each light source to check whether it is visible (soft shadows come from aiming at random points of a light of a given size), plus a random ray to collect the light bounced by the surroundings (*indirect lighting*);
   - a **mirror-like** surface (chrome, car varnish, water) sends one reflected ray; a rough one (`roughness`, brushed metal, wet asphalt) is treated as a crowd of tiny tilted facets, which blurs the reflection and stretches the lights towards the viewer;
   - **glass** splits the ray into a reflected and a refracted part, in proportions given by the Fresnel equations.
3. **A tree of rays.** Each new ray is traced the same way, so reflections of reflections, light seen through a window, or the glow of a street lamp on a wet road all come out of the same few rules. A ray that hits nothing returns the colour of the sky. The tracer walks this tree with a plain loop and a small stack of its own, rather than with a function that calls itself.
4. **Monte Carlo averaging.** Many of these choices are random (which point of the light, which bounce direction, which moment of the exposure). Averaging many random samples per pixel converges to the physically correct image; too few samples leave visible grain, which is why the renderer also includes a denoiser.
5. **From light to picture.** The result is a *radiance* value per pixel, with no upper limit. Like a camera, the renderer then applies exposure, lens effects and a film response curve to obtain a displayable image.

This is the same principle as the renderers used for film and product visualisation; this project implements it in about 3,000 lines of readable C++.

## Quick start

Requirements: `clang++` with C++20 support (Xcode Command Line Tools on macOS) and `make`.

```bash
make run
```

This compiles the program and writes `render.ppm` (1280×720, a little over 2 minutes on a 10-core Mac). To get a PNG on macOS:

```bash
sips -s format png render.ppm --out render.png
```

### `make` targets

| Command        | Effect                                                            |
|----------------|-------------------------------------------------------------------|
| `make release` | optimised build (`build/raytracing`); only changed modules are recompiled |
| `make debug`   | build with memory and undefined-behaviour checks (ASan, UBSan): `build/raytracing-debug` |
| `make run`     | build, then render `data/scene.txt` into `render.ppm`             |
| `make test`    | build and run the unit tests                                      |
| `make test-asan` | the same tests with the memory and undefined-behaviour checks   |
| `make coverage` | run the tests and measure which lines of the engine they reach   |
| `make clean`   | delete `build/`, `render.ppm` and `render.png`                    |

### Command line

```bash
./build/raytracing [scene.txt] [output.ppm] [width] [samples_per_pixel]
```

The width and the number of samples per pixel override the values of the scene file, keeping its aspect ratio. Handy for a quick preview:

```bash
./build/raytracing data/scene.txt preview.ppm 640 16
```

To print the value of a formula written with the names defined in the scene:

```bash
./build/raytracing data/scene.txt --eval "body_half_width(1.2)"
```

## Scenes

| File                                             | Content                                                                 |
|--------------------------------------------------|-------------------------------------------------------------------------|
| [`data/scene.txt`](data/scene.txt)               | foggy, rainy night after sunset: driver, street lamps, wet track, rain and tire spray, motion blur, HDR look |
| [`data/scene_day.txt`](data/scene_day.txt)       | the same car in daylight, under a photographed sky                      |
| `data/sky/kloofendal_48d_partly_cloudy_puresky_4k.hdr` | sky photo (Poly Haven, CC0 licence)                               |

```bash
./build/raytracing data/scene_day.txt day.ppm
```

## Engine features

- **Geometry**: planes, boxes, ellipsoids, tori, cylinders and parametric surfaces (x, y, z as formulas of u, v), all turned into triangles. A bounding volume hierarchy (BVH, built with the surface area heuristic) keeps intersection tests fast with more than a million triangles.
- **Materials**: matte, metal, solid glass, thin glass, varnished paint (with metallic flakes), emissive. Reflections go from mirror-sharp to frosted with one `roughness` setting (GGX microfacets), which also draws the glints of the lamps on a wet road. Any material can have a colour texture and a surface relief (*bump*) given by formulas. Photo textures (PNG files, read by a decoder written for the project) can be laid on any material or used inside the formulas.
- **Regions**: a formula changes the material of part of an object or cuts a hole in it (windows, air intakes, road markings, puddles, helmet visor).
- **Lighting**: sun or moon with soft shadows, sky given by formulas or by an equirectangular HDR photo, point lights and spotlights (headlights with a sharp low-beam cut-off, street lamps), indirect light bouncing between surfaces. With many lamps, `lamp_rays` in `[lighting]` sends shadow rays to only a few of them from each point, on average: the lamps that matter most there always get one, the others by chance, and count for more when they do, so that the light stays right on average (the night scene: 4 rays instead of 30, a third less time for the same grain). From a given point, every lamp is aimed at the same place of its ball, drawn once: the soft shadows stay as smooth, with far fewer random numbers, which are costly on a graphics processor.
- **Fog**: light is attenuated along every ray, with a density that can decrease with altitude; the fog scatters the light of the lamps (halos, light cones), of the moon and of the sky.
- **Camera**: depth of field and motion blur: objects can slide (`shift`) or spin (`spin`) during the exposure.
- **Image**: edge-preserving denoiser, exposure, bloom around bright lights, diffraction star rays, "HDR photo" look (local contrast, saturation), film-like tone curve.
- **Lens and film defects**: vignetting, chromatic aberration and film grain, all adjustable.
- **Rendering**: multithreaded on every core, and deterministic: the same scene always gives the same image (every sample of every pixel has its own random numbers, from a small PCG32 generator).

The two photo textures in [`data/textures/`](data/textures) (road surface and concrete wall) come from [Poly Haven](https://polyhaven.com) and are in the public domain (CC0).

## Scene format

The file is split into `[type name]` sections holding `key = value` lines. Values can be formulas (`sin`, `noise`, `fbm`, `rand`, `smoothstep`, functions and curves defined in the file, etc.). The header of [`data/scene.txt`](data/scene.txt) documents the whole format. An excerpt:

```ini
[variables]
wheel_radius = 0.345
travel = 1.0                    # distance covered during the exposure (motion blur)

[material asphalt]
type = paint
color = 0.105 0.105 0.11
shine = 0.04
bump = 0.00015 * fbm(x * 55, 0.7, z * 55)

[motion wheel_spin]             # wheels roll without slipping
spin = -travel/wheel_radius*180/pi

[cylinder wheel_nut]
repeat = k 5
from = 0.043*cos(2*pi*k/5) 0.043*sin(2*pi*k/5) 0.080
to = 0.043*cos(2*pi*k/5) 0.043*sin(2*pi*k/5) 0.094
radius = 0.007
material = chrome
copies = wheels
motion = wheel_spin
```

A misspelled key triggers a warning at start-up, and every error reports its line number.

## Unit tests

The tests use [Catch2](https://github.com/catchorg/Catch2) v3, bundled as its two amalgamated files in `tests/third_party/catch2/`, so nothing needs installing:

```bash
make test
```

| File                       | What is tested                                                                 |
|----------------------------|--------------------------------------------------------------------------------|
| `tests/test_expr.cpp`      | formula language (precedence, built-ins, functions, curves, functions copied into their callers, errors) and scene file reader |
| `tests/test_geometry.cpp`  | ray-triangle hits, BVH against a brute-force search, shapes, placed copies, moving objects |
| `tests/test_scene.cpp`     | every kind of object from a scene file, regions and holes, copies, mirror images, repetitions, motions, materials, scene errors |
| `tests/test_lights.cpp`    | lamps (spotlights, cut-off, repeated, moving), fog settings, `.hdr` files, sky from a photo |
| `tests/test_lighting.cpp`  | random sampling, Fresnel, refraction, lamp beams and cut-off, fog (against numerical integration), image filters, denoiser |
| `tests/test_png.cpp`       | PNG reader: every pixel format and kind of compressed block (small files written by `tests/data/make_png.py`), damaged files, pictures used in the scene file |
| `tests/test_shading.cpp`   | the path tracer on tiny scenes with a known answer: lamp light, lamps chosen by chance, shadows, sun highlights, flakes, window panes, fog glow, camera and depth of field |
| `tests/test_image.cpp`     | HDR look, bloom, diffraction rays, lens defects, film grain, development settings and chain, PPM files |
| `tests/test_end_to_end.cpp` | whole renders: white furnace (a white ball under an even sky must vanish exactly: no light lost or created), same image whatever the number of threads, small reference scene compared with `tests/data/reference.ppm` |

Run one group with a tag, e.g. `./build/tests/run_tests "[fog]"`.

`make coverage` shows, for each file, the share of lines the tests run (about 99 %), and writes the line-by-line view to `build/coverage/index.html`.

After a change meant to alter the pictures, check the new reference render and save it:

```bash
RAYTRACING_UPDATE_REFERENCE=1 ./build/tests/run_tests "[reference]"
```

## Graphics processor (work in progress)

The renderer runs on the processor. A version for the graphics processor is being prepared, through [WebGPU](https://www.w3.org/TR/webgpu/) so that it runs on macOS (Metal) and on Linux (Vulkan). The engine was put in a shape a graphics processor accepts: no function calling itself, scene and formulas held in plain tables, random numbers of their own for every sample.

Nothing above needs it. The GPU programs use the [wgpu-native](https://github.com/gfx-rs/wgpu-native) library, which is not kept in this repository:

| Command | What it does |
|---|---|
| `make gpu-deps` | downloads the ready-made library for this machine into `third_party/wgpu` (about 14 MB) |
| `make gpu-probe` | finds the graphics processor and checks a first computation on it: the random numbers of the renderer, compared with the processor's |
| `make gpu-hits` | the graphics processor makes the camera rays of the night scene, finds the first triangle each one meets, runs the formulas of the regions there (holes, material) and works out the surface (smoothed normal, relief of the material); the result is compared with the processor's and drawn in `gpu_hits.ppm` (plain color of the materials) |
| `make gpu-render` | the picture of the scene, `gpu_render.ppm`, traced on the graphics processor: the whole tracer (direct light and shadows, paint, metal and glass, sky, bounces of light, fog and its glow), with the samples per pixel of the scene file. The samples are added up on the graphics processor, together with what guides the removal of the grain, and read back once; the picture is then developed as the engine's. The first samples are compared, one by one, with the same tracer running on the processor |

How it is laid out: `src/gpu/` turns the scene into tables of plain numbers and walks them on the processor (no library needed, covered by the unit tests); `gpu/` holds the shaders (`.wgsl`) and the programs that run them, each shader following the processor's walk step by step so that the two can be compared ray by ray. The formulas of the scene file are translated into the shading language when the scene is loaded (`src/gpu/formula_wgsl`): run one instruction at a time, as the processor does, they made the graphics processor about six times slower (`GPU_INTERPRET=1` brings that back, to check one against the other).

The graphics processor computes in single precision, the engine in double, and the pictures match. The random numbers of the formulas (`rand`) are made from whole numbers only, so that both draw exactly the same ones: the usual trick, `sin(n) * 43758.5453`, needs more digits than single precision has.

## Code layout

Each module is a header (`.h`, the interface) and, when it has real work to do, a source file (`.cpp`) compiled on its own. Modules are grouped by layer; each layer only uses the ones above it.

| Folder / file    | Role                                                                                   |
|------------------|----------------------------------------------------------------------------------------|
| `src/core/`      | vectors and rays (`vec3.h`, `ray.h`), colours, constants, random sampling, pixel grids (`pixel_grid.h`: `Image` and per-pixel data), the small machine that runs the compiled formulas (`formula.h`) and the pictures it reads (`picture`) |
| `src/geometry/`  | materials, triangle mesh and BVH (`mesh`), basic shapes (`mesh_builders`), hits and motion (`shapes.h`), the scene as plain tables of materials and moving parts (`objects`) |
| `src/scene/`     | scene file reader (`config`), compiler of the formula language (`expr`: each formula becomes a plain list of instructions, the functions of the file copied in where they are called), HDR and PNG images, scene builder (`scene_loader`) |
| `src/render/`    | sky, lamps, fog, world (scene, sun and trace settings), camera, the path tracer itself (`integrator`), one shading function per kind of material (`materials`) and the multithreaded loop (`renderer`) |
| `src/gpu/`       | the scene as tables for the graphics processor, and their walk on the processor (reference for the shaders) |
| `src/image/`     | blur, bloom, HDR look, denoiser, lens defects, tone curve, `develop` (the whole chain from light to picture), PPM output |
| `src/main.cpp`   | command line: loads the scene, renders, develops and writes the image                  |

## Credits

The sky photo *Kloofendal 48d Partly Cloudy (Pure Sky)* comes from [Poly Haven](https://polyhaven.com/) and is licensed CC0.

[Catch2](https://github.com/catchorg/Catch2) is distributed under the Boost Software License 1.0 (see `tests/third_party/catch2/LICENSE.txt`).
