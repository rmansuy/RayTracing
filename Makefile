CXX      := clang++
CXXFLAGS ?= -std=c++20 -Wall -Wextra -Wpedantic -Isrc
BUILD    := build
TARGET   := $(BUILD)/raytracing
SRCS     := $(wildcard src/*.cpp)
HDRS     := $(wildcard src/*/*.h)

.PHONY: all release debug run clean test test-asan

all: release

release: CXXFLAGS += -O2
release: $(TARGET)

debug: CXXFLAGS += -g -O0 -fsanitize=address,undefined
debug: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@

run: release
	./$(TARGET) data/scene.txt render.ppm

clean:
	rm -rf $(BUILD) render.ppm render.png

# --- Unit tests (Catch2, vendored in tests/third_party/catch2)
TEST_DIR   ?= $(BUILD)/tests
TEST_EXTRA ?=
CATCH_DIR  := tests/third_party/catch2
TEST_SRCS  := $(wildcard tests/*.cpp)
TEST_OBJS  := $(patsubst tests/%.cpp,$(TEST_DIR)/%.o,$(TEST_SRCS))
TEST_FLAGS := -std=c++20 -Wall -Wextra -Wpedantic -O1 -g -Isrc -I$(CATCH_DIR)

test: $(TEST_DIR)/run_tests
	./$(TEST_DIR)/run_tests

# The same tests with the memory and undefined-behaviour checks.
test-asan:
	$(MAKE) test TEST_DIR=$(BUILD)/tests-asan TEST_EXTRA="-fsanitize=address,undefined"

$(TEST_DIR)/catch_amalgamated.o: $(CATCH_DIR)/catch_amalgamated.cpp $(CATCH_DIR)/catch_amalgamated.hpp
	@mkdir -p $(dir $@)
	$(CXX) -std=c++20 -O1 -I$(CATCH_DIR) -c $< -o $@

$(TEST_DIR)/%.o: tests/%.cpp tests/helpers.h $(SRCS) $(HDRS)
	@mkdir -p $(dir $@)
	$(CXX) $(TEST_FLAGS) $(TEST_EXTRA) -c $< -o $@

$(TEST_DIR)/run_tests: $(TEST_OBJS) $(TEST_DIR)/catch_amalgamated.o
	$(CXX) $(TEST_EXTRA) $^ -o $@
