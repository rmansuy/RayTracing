CXX      := clang++
CXXFLAGS ?= -std=c++20 -Wall -Wextra -Wpedantic
BUILD    := build
TARGET   := $(BUILD)/raytraycing
SRCS     := $(wildcard src/*.cpp)
HDRS     := $(wildcard src/*.h)

.PHONY: all release debug run clean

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
