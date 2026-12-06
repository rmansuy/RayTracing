CXX      := clang++
CXXFLAGS ?=
WARNINGS := -std=c++20 -Wall -Wextra -Wpedantic -Isrc
BUILD    := build
TARGET   := $(BUILD)/raytracing
DEBUG_TARGET := $(BUILD)/raytracing-debug

# Every module of the engine is compiled on its own; only the modules whose sources
# (or included headers) changed are compiled again (-MMD writes the dependencies).
ENGINE_SRCS := $(wildcard src/*/*.cpp)
engine_objects = $(patsubst src/%.cpp,$(1)/%.o,$(ENGINE_SRCS))

RELEASE_DIR := $(BUILD)/release
DEBUG_DIR   := $(BUILD)/debug
RELEASE_OBJS := $(call engine_objects,$(RELEASE_DIR)) $(RELEASE_DIR)/main.o
DEBUG_OBJS   := $(call engine_objects,$(DEBUG_DIR)) $(DEBUG_DIR)/main.o
RELEASE_FLAGS := $(WARNINGS) -O2 $(CXXFLAGS)
DEBUG_FLAGS   := $(WARNINGS) -g -O0 -fsanitize=address,undefined $(CXXFLAGS)

.PHONY: all release debug run clean test test-asan coverage gpu-deps gpu-probe gpu-hits gpu-light

all: release

release: $(TARGET)

# With the memory and undefined-behaviour checks (slow): build/raytracing-debug.
debug: $(DEBUG_TARGET)

$(TARGET): $(RELEASE_OBJS)
	$(CXX) $(RELEASE_FLAGS) $^ -o $@

$(DEBUG_TARGET): $(DEBUG_OBJS)
	$(CXX) $(DEBUG_FLAGS) $^ -o $@

$(RELEASE_DIR)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(RELEASE_FLAGS) -MMD -MP -c $< -o $@

$(DEBUG_DIR)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(DEBUG_FLAGS) -MMD -MP -c $< -o $@

run: release
	./$(TARGET) data/scene.txt render.ppm

clean:
	rm -rf $(BUILD) render.ppm render.png

# --- Unit tests (Catch2, vendored in tests/third_party/catch2)
# The tests are linked with the engine modules (all of them but main).
TEST_DIR   ?= $(BUILD)/tests
TEST_EXTRA ?=
CATCH_DIR  := tests/third_party/catch2
TEST_SRCS  := $(wildcard tests/*.cpp)
TEST_OBJS  := $(patsubst tests/%.cpp,$(TEST_DIR)/%.o,$(TEST_SRCS)) $(call engine_objects,$(TEST_DIR)/engine)
TEST_FLAGS := $(WARNINGS) -O1 -g -I$(CATCH_DIR) $(TEST_EXTRA)

test: $(TEST_DIR)/run_tests
	./$(TEST_DIR)/run_tests

# The same tests with the memory and undefined-behaviour checks.
test-asan:
	$(MAKE) test TEST_DIR=$(BUILD)/tests-asan TEST_EXTRA="-fsanitize=address,undefined"

# Share of the engine's lines run by the tests (clang source-based coverage).
# Summary in the terminal; line by line in build/coverage/index.html.
COV_DIR := $(BUILD)/tests-cov
LLVM_COV := xcrun llvm-cov
LLVM_PROFDATA := xcrun llvm-profdata
ifneq ($(shell uname),Darwin)
LLVM_COV := llvm-cov
LLVM_PROFDATA := llvm-profdata
endif
coverage:
	$(MAKE) $(COV_DIR)/run_tests TEST_DIR=$(COV_DIR) TEST_EXTRA="-fprofile-instr-generate -fcoverage-mapping"
	LLVM_PROFILE_FILE=$(COV_DIR)/run.profraw ./$(COV_DIR)/run_tests
	$(LLVM_PROFDATA) merge -sparse $(COV_DIR)/run.profraw -o $(COV_DIR)/run.profdata
	$(LLVM_COV) show $(COV_DIR)/run_tests -instr-profile=$(COV_DIR)/run.profdata -format=html \
		-output-dir=$(BUILD)/coverage -ignore-filename-regex='tests/'
	$(LLVM_COV) report $(COV_DIR)/run_tests -instr-profile=$(COV_DIR)/run.profdata -ignore-filename-regex='tests/'

$(TEST_DIR)/catch_amalgamated.o: $(CATCH_DIR)/catch_amalgamated.cpp $(CATCH_DIR)/catch_amalgamated.hpp
	@mkdir -p $(dir $@)
	$(CXX) -std=c++20 -O1 $(TEST_EXTRA) -I$(CATCH_DIR) -c $< -o $@

$(TEST_DIR)/engine/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(TEST_FLAGS) -MMD -MP -c $< -o $@

$(TEST_DIR)/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(TEST_FLAGS) -MMD -MP -c $< -o $@

$(TEST_DIR)/run_tests: $(TEST_OBJS) $(TEST_DIR)/catch_amalgamated.o
	$(CXX) $(TEST_EXTRA) $^ -o $@

-include $(shell find $(BUILD) -name '*.d' 2>/dev/null)

# ---- Graphics processor (optional: nothing above needs it) ----
# The GPU programs use WebGPU through the wgpu-native library, fetched as a ready-made
# build from its official releases into third_party/wgpu (not kept in the repository).
WGPU_VERSION := v29.0.1.1
WGPU_DIR     := third_party/wgpu
UNAME_S      := $(shell uname -s)
UNAME_M      := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
  WGPU_PACKAGE := wgpu-macos-$(if $(filter arm64,$(UNAME_M)),aarch64,x86_64)-release.zip
  WGPU_LIBS    := -framework Metal -framework QuartzCore -framework Foundation -framework CoreFoundation \
                  -framework IOKit -framework IOSurface -framework CoreGraphics
else
  WGPU_PACKAGE := wgpu-linux-$(if $(filter aarch64,$(UNAME_M)),aarch64,x86_64)-release.zip
  WGPU_LIBS    := -ldl -lm -lpthread
endif

gpu-deps: $(WGPU_DIR)/lib/libwgpu_native.a

$(WGPU_DIR)/lib/libwgpu_native.a:
	@mkdir -p $(WGPU_DIR)
	curl -sSfL -o $(WGPU_DIR)/wgpu.zip https://github.com/gfx-rs/wgpu-native/releases/download/$(WGPU_VERSION)/$(WGPU_PACKAGE)
	unzip -q -o $(WGPU_DIR)/wgpu.zip -d $(WGPU_DIR)
	@rm $(WGPU_DIR)/wgpu.zip
	@touch $@

GPU_FLAGS := -std=c++20 -O2 -Wall -Wextra -Isrc -Igpu -I$(WGPU_DIR)/include
GPU_LINK  := $(WGPU_DIR)/lib/libwgpu_native.a $(WGPU_LIBS)

# Finds the graphics processor and checks a first computation on it.
gpu-probe: $(BUILD)/gpu_probe
	./$(BUILD)/gpu_probe

$(BUILD)/gpu_probe: gpu/gpu_probe.cpp gpu/device.h src/core/sampling.h $(WGPU_DIR)/lib/libwgpu_native.a
	@mkdir -p $(BUILD)
	$(CXX) $(GPU_FLAGS) $< $(GPU_LINK) -o $@

GPU_SHADERS := $(wildcard gpu/*.wgsl)

# Camera rays and the surface each one lands on, on the graphics processor, compared with
# the processor's; writes gpu_hits.ppm.
gpu-hits: $(BUILD)/gpu_hits
	./$(BUILD)/gpu_hits data/scene.txt gpu_hits.ppm

# The night scene lit by its lamps (matte surfaces, shadows; no reflections yet), on the
# graphics processor; writes gpu_light.ppm.
gpu-light: $(BUILD)/gpu_light
	./$(BUILD)/gpu_light data/scene.txt gpu_light.ppm

$(BUILD)/gpu_%: gpu/gpu_%.cpp gpu/device.h gpu/scene_buffers.h $(call engine_objects,$(RELEASE_DIR)) $(WGPU_DIR)/lib/libwgpu_native.a
	@mkdir -p $(BUILD)
	$(CXX) $(GPU_FLAGS) $< $(call engine_objects,$(RELEASE_DIR)) $(GPU_LINK) -o $@
