# AMDC

面向 Windows 上 AMD 显卡的极简 OpenCL 计算层，C++17 实现。

三个头文件加两个源文件，不用 ROCm/HIP SDK，不用 Khronos 头文件，不用导入库，不用 CMake。文件拷进工程，用普通的 MinGW `g++` 编译，就有设备枚举、自动释放的显存缓冲区、带类型的内核参数绑定，以及一套可以直接改的内核。

![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![OpenCL](https://img.shields.io/badge/OpenCL-2.1-orange)
![平台](https://img.shields.io/badge/%E5%B9%B3%E5%8F%B0-Windows%2010%2F11-lightgrey)
![编译器](https://img.shields.io/badge/%E7%BC%96%E8%AF%91%E5%99%A8-MinGW--w64%20g%2B%2B-green)
![许可](https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF-MIT-brightgreen)

## 项目介绍

这层代码只做一件事：把 AMD 显卡的算力变成一组能直接调用的 C++ 对象，中间的 OpenCL 样板代码全部收进库里。具体包括：

- 启动时用 `LoadLibrary` 加载 `OpenCL.dll`，用 `GetProcAddress` 填函数表，编译期不链接任何 OpenCL 库。
- 只枚举 AMD 平台上的 GPU 设备，Intel 和 NVIDIA 的 OpenCL 平台直接跳过，设备序号永远不会落到别家硬件上；选中设备的能力一次读进 `GpuInfo`，后面打印和调度都用这份缓存。
- 把 `context`、`queue`、`program`、`kernel`、`mem` 五种原生句柄包成只许移动的 RAII 类型，任何提前 `return` 都不漏资源。
- `set_arg` 按 `GpuBuffer`、`cl_uint`、`cl_int`、`float` 分成四个重载，把 `int` 传给 `float` 形参这种错误挡在编译期。
- 一维启动自动把 global 尺寸向上取整到 local 的整数倍，不会留下半截工作组。
- 内置一套内核：SAXPY、向量加法、分块矩阵乘法、两级归约求和、点积、逐元素超越函数、蒙特卡洛估算圆周率、二维热传导，流式内核都带 `float4` 版本。
- 内核编译失败时把驱动返回的编译日志原样打出来，带行号。

```mermaid
flowchart LR
    A[你的程序] --> B[cl_load_library]
    B --> C[GpuContext::init]
    C --> D[build 编译内核源码]
    D --> E[buffer 分配 与 write 上传]
    E --> F[set_arg 与 run 启动]
    F --> G[finish 与 read 读回]
    G --> H[CPU 参考实现比对]
```

## 依赖说明

| 项目 | 说明 |
|---|---|
| 操作系统 | Windows 10/11 64 位 |
| 显卡 | 驱动自带 OpenCL 运行时的 AMD 显卡（本机实测 Radeon 680M，gfx1035，AMD-APP 3652.0） |
| 编译器 | 支持 C++17 的 MinGW-w64 `g++`（实测 15.2.0） |
| OpenCL SDK | 不需要 |
| CMake | 不需要 |

加载器按 `OpenCL.dll`、`C:\Windows\System32\OpenCL.dll`、`C:\Windows\System32\amdocl64.dll` 的顺序尝试。有些机器上的 Khronos ICD 注册项缺失，前两个枚举不到设备，第三个路径仍然能找到同一块显卡。

## 项目结构

```
CPPAMDC/
├── cl_runtime.h        OpenCL 接口子集：类型、常量、函数指针表
├── cl_runtime.cpp      动态加载、错误码翻译、统一错误处理
├── gpu.h               GpuInfo、RAII 句柄、GpuContext
├── gpu.cpp             设备枚举、上下文创建、程序编译、启动辅助
├── kernels.h           内嵌的 OpenCL C 内核源码
├── AMDC_tutorial.md    从零上手、接口总表、内核约定、排错
├── readme.md           英文文档（主文档）
├── readme_CN.md        中文文档（本文件）
├── LICENSE             MIT 许可
└── .gitignore
```

## 使用说明

### 接入工程

把五个文件放进工程，或者用 `-I` 指向它们所在目录。一个能跑的最小程序只有三十行：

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

编译运行：

```powershell
g++ -std=c++17 -O3 -march=native -o saxpy_demo.exe saxpy_demo.cpp cl_runtime.cpp gpu.cpp
.\saxpy_demo.exe
```

```
设备 gfx1035 | 6 个计算单元 | 显存 6.22 GB
y[0] = 4.500
```

库里的提示信息是中文的，错误走 `stderr`，进程直接以状态码 1 退出。

### 接口

运行时层：

| 函数 | 作用 |
|---|---|
| `bool cl_load_library(const char* preferred = nullptr)` | 加载运行库并解析函数表，枚举不到平台时返回 false |
| `const char* cl_error_text(cl_int err)` | 错误码转可读文字 |
| `void cl_check(cl_int err, const char* what)` | 非 `CL_SUCCESS` 时打印 `[错误] what 失败，错误码 N（原因）。` 并退出 |
| `extern ClApi g_cl` | 解析好的原生函数表，封装没覆盖到的接口从这里调 |

`GpuContext`：

| 调用 | 作用 |
|---|---|
| `bool init(int device_index)` | 按序号从 AMD GPU 列表里选设备，建上下文与队列，缓存设备信息 |
| `const GpuInfo& info() const` | 设备信息快照 |
| `GpuProgram build(const std::string& source, const std::string& options = "")` | 编译内核源码，失败时打印驱动日志并返回空程序 |
| `GpuKernel kernel(const GpuProgram&, const char* name)` | 取内核对象，找不到时打印原因并退出 |
| `GpuBuffer buffer(std::size_t bytes, cl_mem_flags flags)` | 分配显存，失败直接退出 |
| `void write(const GpuBuffer&, const void* host, std::size_t bytes)` | 阻塞式上传 |
| `void read(const GpuBuffer&, void* host, std::size_t bytes)` | 阻塞式下载 |
| `set_arg(...)` | 绑定缓冲区、无符号整数、有符号整数或单精度浮点 |
| `void run(const GpuKernel&, std::size_t global, std::size_t local = 256)` | 一维启动，global 自动向上取整 |
| `void run2d(const GpuKernel&, gx, gy, lx, ly)` | 二维启动，两个维度都向上取整 |
| `std::size_t kernel_max_workgroup(const GpuKernel&) const` | 该内核在本设备的本地工作组上限 |
| `void finish()` | 等队列全部完成 |
| `queue()`、`device()`、`context()` | 取出原生句柄，给高级用法留口子 |

`GpuBuffer`、`GpuProgram`、`GpuKernel` 都是只许移动的句柄，析构时自动释放；`GpuContext` 既不能拷贝也不能移动，析构时释放命令队列和上下文。这意味着缓冲区必须比上下文先销毁，把 `GpuContext` 声明在最前面不是风格问题，而是正确性问题。

`GpuInfo` 里的字段：`platform_name`、`platform_vendor`、`platform_version`、`device_name`、`device_vendor`、`device_version`、`driver_version`、`opencl_c_version`、`extensions`、`compute_units`、`max_clock_mhz`、`max_work_group`、`cacheline`、`global_mem`、`local_mem`、`max_alloc`、`type`、`unified_memory`、`fp64`。

日志里常用的两个格式化函数：`format_bytes` 输出 `6.22 GB`，`format_count` 输出 `16,777,216`。

### 错误处理

没有异常，也没有静默降级。每次调用要么成功，要么打印中文原因后终止。GPU 代码最危险的失败不是崩溃，而是安静地算出错数，所以这里选择当场失败。

### 内置内核

内核全部放在 [kernels.h](kernels.h) 的一个原始字符串里，首次使用时由驱动编译。

| 内核 | 参数 | 说明 |
|---|---|---|
| `saxpy` | `(x, y, a, n)` | `y = a * x + y` |
| `saxpy4` | `(x4, y4, a, n4)` | `float4` 版本，`n4 = n / 4` |
| `vec_add` | `(a, b, c, n)` | `c = a + b` |
| `vec_add4` | `(a4, b4, c4, n4)` | `float4` 版本 |
| `gemm` | `(A, B, C, n)` | 方阵乘法，16×16 分块走局部内存 |
| `reduce_partial` | `(input, partial, n)` | 求和第一级，每个工作组产出一个部分和 |
| `reduce_partial4` | `(input4, partial, n4)` | `float4` 版本 |
| `reduce_final` | `(partial, output, count)` | 求和第二级，一个工作组把部分和加完 |
| `dot_partial` | `(a, b, partial, n)` | 点积第一级 |
| `dot_partial4` | `(a4, b4, partial, n4)` | `float4` 版本 |
| `math_map` | `(x, y, n)` | `sin(x) * exp(-|x|) + sqrt(|x|)` |
| `math_map4` | `(x4, y4, n4)` | `float4` 版本 |
| `monte_carlo_pi` | `(hits, seed, samples_per_item)` | 原子加到一个计数器，用前先清零 |
| `zero_uint` | `(target)` | 在显卡上把计数器清零 |
| `heat_step` | `(src, dst, nx, ny, alpha)` | 五点差分走一步，边界保持原值 |

几条硬约束：

- `gemm` 用 `run2d(kernel, n, n, 16, 16)` 启动，`n` 最好是 16 的倍数才能跑满工作组。
- 归约类内核的局部内存是 256 个 float，本地工作组必须是 2 的幂且不超过 256；不是 2 的幂时树形归约会漏元素。
- `monte_carlo_pi` 用 `atomic_add` 累加全局计数器，计时前要先跑 `zero_uint`，否则预热的计数会留在里面。
- `heat_step` 不改边界，要求 `nx、ny >= 3`；连续迭代时交换两个缓冲区，不要整块拷贝。

## 实测性能

测试平台：Ryzen 7 6800H，Radeon 680M（gfx1035，运行时报告 6 个计算单元，6.22 GB 共享内存），驱动 3652.0，CPU 侧用 `-O3 -march=native -fopenmp`。流式内核跑 1600 万个单精度，矩阵乘法 1024³，蒙特卡洛 2.68 亿样本，热传导 2048² 走 100 步。CPU 列是同一台机器上手写的参考实现。

| 工作负载 | GPU | CPU | GPU/CPU |
|---|---|---|---|
| SAXPY | 2.7–3.2 ms，63–74 GB/s | 11–13 ms，单线程 | 4.5 倍 |
| 向量加法 | 2.9–3.5 ms，57–70 GB/s | 11 ms，单线程 | 2.6 倍 |
| 求和 | 0.80 ms，82–84 GB/s | 12 ms，单线程双精度 | 13 倍 |
| 点积 | 1.5–1.7 ms | 11.7 ms，单线程双精度 | 6.8 倍 |
| 超越函数 | 0.89 ms，90 亿个/秒 | 44 ms，1.9 亿个/秒 | 47 倍 |
| 矩阵乘法 | 6.4 ms，330 GFLOPS | 81 ms，全核 26.5 GFLOPS | 11 倍 |
| 蒙特卡洛 π | 4.0 ms，672 亿样本/秒 | — | — |
| 热传导 | 49 ms，8500 MCUPS | 259 ms，1600 MCUPS | 2.7 倍 |

核显和 CPU 共用内存带宽，纯访存内核只比单线程 CPU 快四五倍，不可能出现独显那种十几倍差距；计算密集的超越函数和矩阵乘法才是 GPU 真正拉开距离的地方。因为频率和内存都被整机共享，同一台机器连跑几次，数字上下浮动两成很正常。

## 计时方法

核显最容易测错的地方是每次启动后都同步一次：显卡一直停在低频，测出来的吞吐只有稳态的一半。稳定的写法是先预热、再连续入队、最后统一同步：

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

## 校验习惯

内核写错通常不会崩，只会安静地算错。做法是先写 CPU 参考实现，每次运行都逐元素比对：

```cpp
double max_rel = 0.0;
for (std::size_t i = 0; i < n; ++i) {
    const double ref = static_cast<double>(cpu[i]);
    const double got = static_cast<double>(gpu_result[i]);
    const double rel = std::fabs(ref - got) / (std::fabs(ref) + 1e-12);
    max_rel = std::max(max_rel, rel);
}
```

起步容差：单次逐元素运算 `1e-5`，超越函数 `1e-4`，累加很长的矩阵乘法 `2e-4`。归约类结果和 CPU 双精度累加比相对误差，因为求和顺序不同。输出里出现 `NaN` 或 `Inf` 一律判失败。蒙特卡洛按八倍标准差判定，小样本不会误报。

## 实现要点

- **不依赖 SDK 头文件。** OpenCL 接口子集在本地声明，运行时填函数表，装了 MinGW 就能编译，可执行文件也没有 OpenCL 导入依赖。
- **内核内嵌。** OpenCL C 源码是 `kernels.h` 里的原始字符串，运行时不需要找 `.cl` 文件，工具链里也不需要离线编译器。
- **快速失败。** `cl_check` 打印翻译好的原因后退出。返回半成品结果才是 GPU bug 昂贵的根源。
- **析构顺序有讲究。** 缓冲区、程序、内核必须比创建它们的 `GpuContext` 先销毁，所以上下文声明在最前面。
- **`float4` 路径。** 长度能被四整除时走向量版本，访存指令和地址计算都少一截。
- **只用单精度。** 核显的 FP64 吞吐远低于 FP32，这层代码面向预处理和交互式计算。

## 已知边界

- **只支持 Windows。** 加载器基于 `LoadLibrary`，要上 POSIX 只需把 `cl_runtime.cpp` 里的加载换成 `dlopen`，其余代码不用动。
- **运行时编译。** 每次启动都现场编译内核，几十毫秒的开销对交互程序可以接受，对毫秒级批量任务偏重。
- **单命令队列。** 所有任务串行入队，没有多流并发，也没有跨内核的事件依赖。
- **只做方阵乘法。** `gemm` 只处理 `n x n`，通用的 `M x N x K` 需要给内核补上维度参数。
- **教学级 GEMM。** 16×16 分块在这块核显上约 330 GFLOPS；rocBLAS 靠寄存器分块和按形状选内核还能再高。

## 贡献指南

欢迎提 issue 和 pull request。提交前请先做三件事：

1. 编译 [AMDC_tutorial.md](AMDC_tutorial.md) 里的 SAXPY 示例，确认输出 `y[0] = 4.500`。
2. 改了内核就补一份 CPU 参考比对，并在描述里写清用的容差。
3. 保持现有风格：中文注释以句号结尾，常量用 `V_` 前缀，变量用蛇形命名，内核源码仍然放在 `kernels.h` 里，构建保持一条命令。

## 联系作者

谙弆悕博士（Ailan Anjuxi）
📫 邮箱：anjuxi.ME@outlook.com
📞 SIP 电话：sip:anjuxi@sip.linphone.org

> © 2026 谙弆悕博士（Ailan Anjuxi），All rights reserved.
