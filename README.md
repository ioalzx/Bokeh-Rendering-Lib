# Bokeh Rendering Library

Render depth-dependent bokeh from a color image, a registered grayscale depth map, and an aperture image. The CLI and C++17 shared library use CPU OpenCV 4.

## Ubuntu

From the repository root on Ubuntu 22.04 or 24.04:

```bash
sudo apt-get update
sudo apt-get install -y cmake g++ libopencv-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/bokeh_from_depth --source source.jpg --depth depth.png \
  --kernel kernel_1.png --output build/bokeh-kernel-1.png \
  --focus 0.4 --aperture 1 --blur-strength 0.03
./build/bokeh_from_depth --source source.jpg --depth depth.png \
  --kernel kernel_2.png --output build/bokeh-kernel-2.png
ctest --test-dir build --output-on-failure
```

The install command uses APT's default recommendations to obtain the Make build tool through CMake. The repository's reference `result.png` is independent of the commands above.

## Google Colab

Paste this into a single code cell in a fresh Colab runtime. Images are written under `/content/Bokeh-Rendering-Lib/build`.

```bash
%%bash
set -e
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y cmake g++ libopencv-dev
cd /content
git clone --branch refactor/optimize https://github.com/ioalzx/Bokeh-Rendering-Lib.git
cd Bokeh-Rendering-Lib
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/bokeh_from_depth --source source.jpg --depth depth.png \
  --kernel kernel_1.png --output build/bokeh-kernel-1.png \
  --focus 0.4 --aperture 1 --blur-strength 0.03
./build/bokeh_from_depth --source source.jpg --depth depth.png \
  --kernel kernel_2.png --output build/bokeh-kernel-2.png
ctest --test-dir build --output-on-failure
```

## Rendering options

- `--source` and `--depth` take registered images with identical pixel dimensions. Depth is loaded as 8-bit grayscale. White maps to near (0) and black maps to far (1).
- `--kernel` takes an aperture image. Its grayscale intensity determines the convolution weights.
- `--output` takes a writable image path with an OpenCV-supported extension. PNG preserves the rendered pixels.
- `--focus` sets the focal plane between 0 and 1. The default is 0.4.
- `--aperture` scales the in-focus depth band, capped at width 1. Higher values keep a wider depth band sharp. The default is 1.
- `--blur-strength` scales the defocus diameter. Zero returns the source pixels. The default is 0.03.
- `--threads` sets OpenCV's positive worker count. With the flag omitted, OpenCV chooses the count.
- `--help` shows command syntax.

For C++, include `bokeh_utils.h` and link `bokeh_from_depth_lib`. The `render_bokeh` entry point accepts a BGR `CV_8UC3` source and `CV_8UC1` depth and kernel matrices, leaves inputs intact, and returns an owning BGR matrix. The legacy CPU C ABI and its `release` function remain available for packed double buffers. The CPU build removes the Torch/CUDA entry points and tensor helpers.

The CTest suite runs the CLI with both bundled kernels, checks the rendered images' dimensions and pixel differences, verifies that zero blur reproduces the source, and checks rejection of a mismatched depth image. See the [Ubuntu Docker measurements](benchmarks/README.md) for the build and benchmark reproduction commands.
