# Ubuntu 24.04 Docker benchmark

The original master commit `ccb41a11602cc287c5ab0b3c47649dbd88359468` fails configuration in the Ubuntu container at `find_package(Torch REQUIRED)` with missing `TorchConfig.cmake`. Its build also contains Windows-specific dependency paths and export annotations.

[baseline-compat.patch](baseline-compat.patch) makes only the original CPU path runnable and measurable. It links the distro OpenCV and TBB packages, disables the unused Torch/CUDA code, and adapts the declarations and OpenCV includes. The harness supplies the bundled sample paths, reads the kernel before the timer, and starts timing before image conversion. The baseline retains its original double-precision filtering, full-layer copies, TBB loops, and multiband composition. TBB's headers and CMake configuration are installed transitively by `libopencv-dev` on this image.

## Reproduce

Run from the refactor branch's repository root. The Docker CLI can also be invoked as `/home/ioalzx/.local/bin/docker` on the development machine.

```bash
set -euo pipefail
baseline_root=$(mktemp -d)
git archive ccb41a11602cc287c5ab0b3c47649dbd88359468 | tar -x -C "$baseline_root"
git -C "$baseline_root" apply --unidiff-zero "$PWD/benchmarks/baseline-compat.patch"
docker run --rm -v "$PWD:/repo:ro" -v "$baseline_root:/baseline:ro" \
  ubuntu@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 bash -ec '
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y cmake g++ libopencv-dev
    nproc
    grep -m1 "model name" /proc/cpuinfo
    dpkg-query -W cmake g++ libopencv-dev libtbb-dev
    cmake -S /baseline -B /tmp/bokeh-baseline-build -DCMAKE_BUILD_TYPE=Release
    cmake --build /tmp/bokeh-baseline-build --parallel
    cmake -S /repo -B /tmp/bokeh-build -DCMAKE_BUILD_TYPE=Release
    cmake --build /tmp/bokeh-build --parallel
    ctest --test-dir /tmp/bokeh-build -V
    bash /repo/benchmarks/run.sh /tmp/bokeh-baseline-build /tmp/bokeh-build /repo /tmp/bokeh-results
  ' | tee /tmp/bokeh-verification.log
```

Each sample uses `source.jpg`, `depth.png`, one of the two bundled kernels, focus 0.4, blur strength 0.03, aperture 1, 8 depth bins, highlight exponent 3, and two-band OpenCV multiband blending. For each kernel and thread count the script warms up both implementations once, then takes five measurements per implementation in alternating order. It reports the median of render-only steady-clock seconds. JPEG/PNG decoding, PNG writing, and process startup are outside the timed interval. Per-input conversion, filters, and composition are included. The baseline caps both TBB and OpenCV; the refactor uses OpenCV's thread setting. The script also compares the final output pixels at each configuration.

## Results

The Ubuntu 24.04 Docker run used OpenCV 4.6.0, GCC 13.3.0, and CMake 3.28.3 on a Ryzen 7 5800X host with six logical CPUs visible inside the container. Both C++17 Release builds completed. The refactor compiled with `-Wall -Wextra -Wpedantic` and emitted no compiler warnings.

| Kernel | Threads | Baseline median (s) | Refactor median (s) | Speedup | Mean absolute baseline difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| `kernel_1.png` | 1 | 1.529137 | 0.678319 | 2.25× | 7.16e-06 |
| `kernel_1.png` | 4 | 0.714634 | 0.449444 | 1.59× | 7.16e-06 |
| `kernel_2.png` | 1 | 1.530547 | 0.676924 | 2.26× | 3.18e-06 |
| `kernel_2.png` | 4 | 0.698495 | 0.445903 | 1.57× | 3.18e-06 |

Refactor 4-thread speedup over 1 thread was 1.51× for kernel 1 and 1.52× for kernel 2.

CTest validated both `1773x1182` rendered outputs. The mean absolute BGR differences from the source were 15.112 and 14.2312. The two kernels differed by 2.8391 per channel on average, and zero blur differed from the source by 0.

```text
1/1 Test #1: bokeh_e2e ........................   Passed    1.61 sec
100% tests passed, 0 tests failed out of 1
```

Individual timings and the CTest output are in [ubuntu-24.04-results.txt](ubuntu-24.04-results.txt).
