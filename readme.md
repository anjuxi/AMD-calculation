# AMDC

A minimal OpenCL compute layer for AMD GPUs on Windows, written in C++17.

Three headers and two source files, no ROCm/HIP SDK, no Khronos headers, no import library, no CMake. Drop the files into your project, compile with a plain MinGW `g++`, and you get device enumeration, RAII-managed buffers, typed kernel arguments and a small kernel suite to start from.

![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![OpenCL](https://img.shields.io/badge/OpenCL-2.1-orange)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-lightgrey)
![Compiler](https://img.shields.io/badge/compiler-MinGW--w64%20g%2B%2B-green)
![License](https://img.shields.io/badge/license-MIT-brightgreen)

## What it is

- Loads `OpenCL.dll` at runtime and resolves the function table with `LoadLibrary` and `GetProcAddress`, so nothing is linked against OpenCL at build time.
- Enumerates AMD OpenCL platforms and their GPU devices only; Intel and NVIDIA platforms are skipped, so a device index can never point at the wrong vendor's hardware. The capabilities of the chosen device are cached in one `GpuInfo` struct.
- Wraps the five raw handles (`context`, `queue`, `program`, `kernel`, `mem`) in move-only RAII types, so every early `return` releases what it took.
- Splits `set_arg` into `GpuBuffer`, `cl_uint`, `cl_int` and `float` overloads, so passing an `int` where the kernel expects a `float` does not compile.
- Rounds the global size up to a multiple of the local size, so a one-dimensional launch never leaves a ragged edge.
- Ships an embedded kernel suite: SAXPY, vector add, tiled GEMM, two-stage reduction, dot product, element-wise transcendentals, Monte Carlo Pi and a 2D heat stencil, with `float4` variants for the streaming ones.
- Surfaces the driver's build log verbatim when a kernel fails to compile, line numbers included.

```mermaid
flowchart LR
    A[Your program] --> B[cl_load_library]
    B --> C[GpuContext::init]
    C --> D[build OpenCL C source]
    D --> E[buffer and write]
    E --> F[set_arg and run]
    F --> G[finish and read]
    G --> H[CPU reference check]
```

## Requirements

| Item | Notes |
|---|---|
| OS | Windows 10/11 x64 |
| GPU | Any AMD GPU whose driver ships an OpenCL runtime (tested on Radeon 680M, gfx1035, AMD-APP 3652.0) |
| Compiler | MinGW-w64 `g++` with C++17 (tested with 15.2.0) |
| OpenCL SDK | Not required |
| CMake | Not required |

The loader tries `OpenCL.dll`, then `C:\Windows\System32\OpenCL.dll`, then `C:\Windows\System32\amdocl64.dll`. If the Khronos ICD registry entry is missing on a machine, the third path still reaches the same device.

## Project layout

```
CPPAMDC/
├── cl_runtime.h        OpenCL ABI subset: types, constants, function table
├── cl_runtime.cpp      runtime loader, error text, fail-fast error handling
├── gpu.h               GpuInfo, RAII handles, GpuContext
├── gpu.cpp             device enumeration, context, program build, dispatch
├── kernels.h           embedded OpenCL C kernel suite
├── AMDC_tutorial.md    step-by-step guide, API reference, troubleshooting
├── readme.md           English documentation (this file)
├── readme_CN.md        Chinese documentation
├── LICENSE             MIT
└── .gitignore
```

## Getting started

Put the five files next to your source, or point `-I` at their directory. A complete working program is thirty lines:

```cpp
#include <cstdio>
#include <vector>

#include "cl_runtime.h"
#include "gpu.h"

static const char* V_SOURCE = R"(
__kernel void saxpy(__global const float* x, __global float* y,
                    const float a, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}
)";

int main() {
    if (!cl_load_library()) {
        return 1;
    }
    GpuContext gpu;
    if (!gpu.init(0)) {
        return 1;
    }

    GpuProgram program = gpu.build(V_SOURCE);
    GpuKernel kernel = gpu.kernel(program, "saxpy");

    const std::size_t n = 1u << 20;
    const std::size_t bytes = n * sizeof(float);
    std::vector<float> x(n, 1.0f);
    std::vector<float> y(n, 2.0f);
    GpuBuffer dev_x = gpu.buffer(bytes, CL_MEM_READ_ONLY);
    GpuBuffer dev_y = gpu.buffer(bytes, CL_MEM_READ_WRITE);
    gpu.write(dev_x, x.data(), bytes);
    gpu.write(dev_y, y.data(), bytes);

    gpu.set_arg(kernel, 0, dev_x);
    gpu.set_arg(kernel, 1, dev_y);
    gpu.set_arg(kernel, 2, 2.5f);
    gpu.set_arg(kernel, 3, static_cast<cl_uint>(n));
    gpu.run(kernel, n, 256);
    gpu.finish();

    gpu.read(dev_y, y.data(), bytes);
    std::printf("y[0] = %.3f\n", y[0]);
    return 0;
}
```

Build and run:

```powershell
g++ -std=c++17 -O3 -march=native -o saxpy_demo.exe saxpy_demo.cpp cl_runtime.cpp gpu.cpp
.\saxpy_demo.exe
```

```
设备 gfx1035 | 6 个计算单元 | 显存 6.22 GB
y[0] = 4.500
```

Runtime messages are Chinese on purpose; `[错误]` lines go to `stderr` and the process exits with status 1.

## API

### Runtime layer

| Function | Purpose |
|---|---|
| `bool cl_load_library(const char* preferred = nullptr)` | Load the runtime and resolve the function table; returns false when no usable platform is found |
| `const char* cl_error_text(cl_int err)` | Translate an OpenCL error code to readable text |
| `void cl_check(cl_int err, const char* what)` | Print `[错误] what 失败，错误码 N（原因）。` and exit on failure |
| `extern ClApi g_cl` | Resolved function pointer table, for anything the wrapper does not cover |

### GpuContext

| Call | Purpose |
|---|---|
| `bool init(int device_index)` | Pick an AMD GPU by flat index, create context and queue, cache `GpuInfo` |
| `const GpuInfo& info() const` | Cached device snapshot |
| `GpuProgram build(const std::string& source, const std::string& options = "")` | Compile OpenCL C; on failure prints the driver log and returns an empty program |
| `GpuKernel kernel(const GpuProgram&, const char* name)` | Create a kernel object; on failure prints the reason and exits |
| `GpuBuffer buffer(std::size_t bytes, cl_mem_flags flags)` | Allocate device memory; aborts on failure |
| `void write(const GpuBuffer&, const void* host, std::size_t bytes)` | Blocking upload |
| `void read(const GpuBuffer&, void* host, std::size_t bytes)` | Blocking download |
| `void set_arg(const GpuKernel&, cl_uint index, GpuBuffer / cl_uint / cl_int / float)` | Typed argument binding |
| `void run(const GpuKernel&, std::size_t global, std::size_t local = 256)` | 1D launch, global rounded up to a local multiple |
| `void run2d(const GpuKernel&, std::size_t gx, std::size_t gy, std::size_t lx, std::size_t ly)` | 2D launch, both dimensions rounded up |
| `std::size_t kernel_max_workgroup(const GpuKernel&) const` | Workgroup cap for this kernel on this device |
| `void finish()` | Wait for everything in the queue |
| `queue()`, `device()`, `context()` | Raw handles for code the wrapper does not cover |

`GpuBuffer`, `GpuProgram` and `GpuKernel` are move-only handles that release in their destructor. `GpuContext` is neither copyable nor movable; it releases the queue and the context when it goes out of scope, which means buffers must be destroyed before the context — declare the context first.

### Device information

`GpuInfo` carries `platform_name`, `platform_vendor`, `platform_version`, `device_name`, `device_vendor`, `device_version`, `driver_version`, `opencl_c_version`, `extensions`, `compute_units`, `max_clock_mhz`, `max_work_group`, `cacheline`, `global_mem`, `local_mem`, `max_alloc`, `type`, `unified_memory` and `fp64`.

Two helpers format the numbers for logs: `format_bytes(6.22 GB)` and `format_count(16,777,216)`.

### Error model

There are no exceptions and no silent fallbacks. Every call either succeeds or prints a Chinese reason and terminates. The intent is that a broken kernel or a wrong argument fails on the spot instead of producing numbers that look plausible.

## Included kernels

All kernels live in `kernels.h` as one raw string literal and are compiled on first use.

| Kernel | Signature | Notes |
|---|---|---|
| `saxpy` | `(x, y, a, n)` | `y = a * x + y` |
| `saxpy4` | `(x4, y4, a, n4)` | `float4` version, `n4 = n / 4` |
| `vec_add` | `(a, b, c, n)` | `c = a + b` |
| `vec_add4` | `(a4, b4, c4, n4)` | `float4` version |
| `gemm` | `(A, B, C, n)` | square matrices, 16x16 tiles in local memory |
| `reduce_partial` | `(input, partial, n)` | first stage of a sum, one float per workgroup |
| `reduce_partial4` | `(input4, partial, n4)` | `float4` version |
| `reduce_final` | `(partial, output, count)` | second stage, one workgroup reduces the partials |
| `dot_partial` | `(a, b, partial, n)` | first stage of a dot product |
| `dot_partial4` | `(a4, b4, partial, n4)` | `float4` version |
| `math_map` | `(x, y, n)` | `sin(x) * exp(-|x|) + sqrt(|x|)` |
| `math_map4` | `(x4, y4, n4)` | `float4` version |
| `monte_carlo_pi` | `(hits, seed, samples_per_item)` | atomic add into one counter, zero it first |
| `zero_uint` | `(target)` | reset a `cl_uint` counter on the device |
| `heat_step` | `(src, dst, nx, ny, alpha)` | one explicit 5-point stencil step, fixed boundaries |

Constraints that matter:

- A 16x16 workgroup (`run2d(kernel, n, n, 16, 16)`) for `gemm`, and `n` should be a multiple of 16 for full occupancy.
- Reduction kernels use `__local` scratch of 256 floats, so the local size must be a power of two no larger than 256. They also assume it is a power of two, otherwise the tree misses elements.
- `monte_carlo_pi` accumulates with `atomic_add` into a global `cl_uint`; run `zero_uint` before a measurement, or the count from warm-up runs stays in.
- `heat_step` keeps the boundary ring unchanged and needs `nx, ny >= 3`; ping-pong two buffers instead of copying.

## Performance snapshot

Ryzen 7 6800H with Radeon 680M (gfx1035, 6 compute units, 6.22 GB shared memory), driver 3652.0, `-O3 -march=native -fopenmp`. Streaming kernels moved 16M floats, GEMM is 1024³, Monte Carlo 268M samples, heat 2048² × 100 steps. The CPU column is a hand-written reference on the same machine.

| Workload | GPU | CPU | GPU / CPU |
|---|---|---|---|
| SAXPY | 2.7–3.2 ms, 63–74 GB/s | 11–13 ms, 1 thread | 4.5x |
| Vector add | 2.9–3.5 ms, 57–70 GB/s | 11 ms, 1 thread | 2.6x |
| Sum | 0.80 ms, 82–84 GB/s | 12 ms, 1 thread, double | 13x |
| Dot product | 1.5–1.7 ms | 11.7 ms, 1 thread, double | 6.8x |
| Transcendentals | 0.89 ms, 9.0 G elem/s | 44 ms, 0.19 G elem/s | 47x |
| GEMM | 6.4 ms, 330 GFLOPS | 81 ms, all cores, 26.5 GFLOPS | 11x |
| Monte Carlo Pi | 4.0 ms, 67 G samples/s | — | — |
| Heat stencil | 49 ms, 8,500 MCUPS | 259 ms, 1,600 MCUPS | 2.7x |

The integrated GPU shares memory bandwidth with the CPU, so streaming kernels lead a single CPU thread by four to five times, not an order of magnitude. Compute-heavy work — transcendentals, GEMM — is where the GPU actually pulls ahead. Numbers swing by roughly 20% between runs because clocks and memory traffic are shared with everything else on the machine.

## Timing methodology

The single most common way to under-measure an integrated GPU is to synchronize after every launch. The device stays in a low clock state and reports about half of its steady-state throughput. The pattern that gives stable numbers:

```cpp
// 预热几轮，让显卡退出低频状态，预热不计时。
for (int i = 0; i < 3; ++i) {
    gpu.run(kernel, global, local);
}
gpu.finish();

// 连续入队，中间不等待。
const auto begin = std::chrono::steady_clock::now();
for (int i = 0; i < repeat; ++i) {
    gpu.run(kernel, global, local);
}
// 只在最后同步一次，总时间除以次数才是持续吞吐。
gpu.finish();
const double ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - begin).count() / repeat;
```

## Verification

A wrong GPU kernel usually does not crash; it quietly returns wrong numbers. The habit this project follows is to write the CPU version first and compare every run:

```cpp
double max_rel = 0.0;
for (std::size_t i = 0; i < n; ++i) {
    const double ref = static_cast<double>(cpu[i]);
    const double got = static_cast<double>(gpu_result[i]);
    const double rel = std::fabs(ref - got) / (std::fabs(ref) + 1e-12);
    max_rel = std::max(max_rel, rel);
}
```

Starting tolerances: `1e-5` for a single element-wise operation, `1e-4` for transcendentals, `2e-4` for GEMM with long accumulations. Reductions compare against a double-precision CPU accumulation by relative error, since the summation order differs. Any `NaN` or `Inf` in the output fails the check. Monte Carlo results are judged against eight standard deviations instead of a relative tolerance.

## Design notes

- **No SDK headers.** The subset of the OpenCL ABI that this code uses is declared locally, and the loader resolves the rest at runtime. Compilation works with a plain MinGW install, and the executable has no OpenCL import dependency.
- **Kernels are embedded.** The OpenCL C source is a raw string literal in `kernels.h`, so there is no `.cl` file to locate at runtime and no offline compiler in the toolchain.
- **Fail fast.** `cl_check` prints the translated error and exits. The alternative — returning partial results — is what makes GPU bugs expensive.
- **RAII everywhere.** Destruction order matters: buffers, programs and kernels must die before the `GpuContext` that created them, so declaring the context first is not a style preference.
- **`float4` paths.** Streaming kernels have vectorized variants used when the length is divisible by four. Fewer memory instructions, less address arithmetic.
- **Single precision.** The integrated GPU's FP64 rate is far below FP32, and the target is preprocessing and interactive work.

## Limitations

- **Windows only.** The loader is built on `LoadLibrary`; a POSIX port needs `dlopen` in `cl_runtime.cpp` and nothing else.
- **Runtime compilation.** Every program is compiled at startup, which costs tens of milliseconds. Fine for interactive work, wrong for millisecond-scale batch jobs.
- **Single queue.** Everything is enqueued on one command queue, so there is no multi-stream overlap and no event-based dependency between kernels.
- **Square GEMM.** `gemm` handles `n x n` only; general `M x N x K` needs the extra dimension parameters added to the kernel.
- **Teaching-grade GEMM.** The 16x16 tiled kernel reaches about 330 GFLOPS on this iGPU. rocBLAS goes further with register blocking and shape-specific kernels.

## Contributing

Issues and pull requests are welcome. Before sending a change:

1. Compile the SAXPY example in [AMDC_tutorial.md](AMDC_tutorial.md) and confirm it prints `y[0] = 4.500`.
2. If you touch a kernel, add a CPU reference comparison to your own test driver and state the tolerance you used.
3. Keep the style: Chinese comments ending with a full stop, `V_` prefix for constants, `snake_case` for variables, kernel source inside `kernels.h` so the build stays a single command.

## License

MIT, see [LICENSE](LICENSE).

## Contact

谙弆悕博士（Ailan Anjuxi）
📫 anjuxi.ME@outlook.com
📞 sip:anjuxi@sip.linphone.org

> © 2026 谙弆悕博士（Ailan Anjuxi），All rights reserved.
