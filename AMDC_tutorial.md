# AMDC 教程

AMDC 是这个仓库里的加速计算层：不依赖 ROCm、不依赖 OpenCL SDK、不依赖 CMake，只用三个头文件加两个源文件，把 AMD 显卡的计算能力暴露成一组 C++ 对象和函数。

读完这份教程，你能做到：

- 在自己的程序里初始化显卡、分配显存、上传数据。
- 写一段 OpenCL C 内核，编译、启动、读回结果。
- 用正确的方式计时和调优，避免测出只有一半的吞吐。
- 知道出错时该看哪里。

全文的示例都用项目里的真实接口，可以直接编译运行。要查某个函数的签名和失败行为，直接看第三章的接口总表。

---

## 一、它是什么，不是什么

**是**：一个极简的 OpenCL 运行时封装。它负责加载运行库、枚举设备、建上下文和命令队列、编译内核、分配缓冲区、设参数、入队、同步，并用 RAII 管住所有句柄的释放。

**不是**：编译器、BLAS 库、深度学习框架。AMDC 里没有自动微分、没有算子融合、没有 autotuning，也没有多队列调度。

| 你想要的 | 对应的东西 |
|---|---|
| 直接调 AMD 显卡 | AMDC（本教程） |
| 矩阵乘、归约、热传导这类现成内核 | [kernels.h](kernels.h)，第四章有清单 |
| 自己写算子 | 第五章的内核约定 |

依赖只有一个：显卡驱动自带的 OpenCL 运行库。程序启动时动态加载 `OpenCL.dll`，如果系统里 Khronos 的 ICD 注册项缺失，会依次退到 `C:\Windows\System32\OpenCL.dll` 和 `C:\Windows\System32\amdocl64.dll`。

设备列表只收 AMD 平台上的 GPU。同一台机器如果还装了 Intel 或 NVIDIA 的 OpenCL 运行时，它们的平台会被跳过，`init` 的序号只对应 AMD 显卡。

---

## 二、最小可运行程序

工程里放四个文件：`cl_runtime.h`、`cl_runtime.cpp`、`gpu.h`、`gpu.cpp`，编译时如果用 `-I` 指向它们所在目录，就可以直接 `#include "gpu.h"`。

```cpp
// saxpy 示例：y = a * x + y，演示 AMDC 的完整生命周期。
#include <cstdio>
#include <vector>

#include "cl_runtime.h"
#include "gpu.h"

// 内核源码以字符串形式内嵌，启动时由驱动编译，不需要额外的 .cl 文件和离线工具链。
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
    // 一、加载 OpenCL 运行库，失败说明驱动没装好，后面都不用试了。
    if (!cl_load_library()) {
        std::fprintf(stderr, "[错误] 加载 OpenCL 运行库失败！\n");
        return 1;
    }

    // 二、初始化显卡，参数是设备序号，多卡时用来挑卡。
    GpuContext gpu;
    if (!gpu.init(0)) {
        return 1;
    }
    const GpuInfo& info = gpu.info();
    std::printf("设备 %s | %u 个计算单元 | 显存 %s\n", info.device_name.c_str(),
                info.compute_units, format_bytes(info.global_mem).c_str());

    // 三、编译内核源码并取出内核对象，编译失败会打印驱动日志。
    GpuProgram program = gpu.build(V_SOURCE);
    if (program.prog == nullptr) {
        return 1;
    }
    GpuKernel kernel = gpu.kernel(program, "saxpy");

    // 四、分配显存并上传数据，缓冲区出了作用域自动释放。
    const std::size_t n = 1u << 20;
    const std::size_t bytes = n * sizeof(float);
    std::vector<float> x(n, 1.0f);
    std::vector<float> y(n, 2.0f);
    GpuBuffer dev_x = gpu.buffer(bytes, CL_MEM_READ_ONLY);
    GpuBuffer dev_y = gpu.buffer(bytes, CL_MEM_READ_WRITE);
    gpu.write(dev_x, x.data(), bytes);
    gpu.write(dev_y, y.data(), bytes);

    // 五、设参数并启动。参数顺序必须和内核签名一一对应。
    gpu.set_arg(kernel, 0, dev_x);
    gpu.set_arg(kernel, 1, dev_y);
    gpu.set_arg(kernel, 2, 2.5f);
    gpu.set_arg(kernel, 3, static_cast<cl_uint>(n));
    gpu.run(kernel, n, 256);
    gpu.finish();

    // 六、读回结果。y[0] 应该等于 2.5 * 1.0 + 2.0 = 4.5。
    gpu.read(dev_y, y.data(), bytes);
    std::printf("y[0] = %.3f\n", y[0]);
    return 0;
}
```

编译（源文件和库文件在同一目录）：

```powershell
g++ -std=c++17 -O3 -march=native -o saxpy_demo.exe saxpy_demo.cpp cl_runtime.cpp gpu.cpp
```

输出：

```
设备 gfx1035 | 6 个计算单元 | 显存 6.22 GB
y[0] = 4.500
```

注意 `GpuContext gpu;` 必须声明在缓冲区之前：上下文析构时要释放命令队列，如果缓冲区还活着就会操作已经释放的上下文。

---

## 三、接口总表与对象模型

四个对象，一条链：`GpuContext` 管设备，`GpuProgram` 管编译产物，`GpuKernel` 管可启动的函数，`GpuBuffer` 管显存。下面按层把对外暴露的每一个函数列出来。

### 3.1 运行时层（cl_runtime.h）

| 函数 | 说明 | 示例 |
|---|---|---|
| `bool cl_load_library(const char* preferred = nullptr)` | 加载 OpenCL 动态库并解析全部函数地址，含平台枚举自检。`preferred` 留空按默认顺序尝试。返回 false 表示环境不可用 | `if (!cl_load_library()) { return 1; }` |
| `const char* cl_error_text(cl_int err)` | 把错误码翻成中文原因，日志里直接打 | `std::printf("%s\n", cl_error_text(err));` |
| `void cl_check(cl_int err, const char* what)` | 检查返回值，非 `CL_SUCCESS` 时打印 `[错误] what 失败，错误码 N（原因）。` 并终止进程 | `cl_check(err, "写缓冲区");` |
| `extern ClApi g_cl` | 已解析的函数指针表，加载成功后可当普通函数调用 | `g_cl.clFinish(gpu.queue());` |

`ClApi` 里可直接使用的原生函数（一般不需要，属于逃生口）：

| 成员 | 用途 | 配套释放 |
|---|---|---|
| `clGetPlatformIDs` / `clGetPlatformInfo` | 枚举平台与平台属性 | — |
| `clGetDeviceIDs` / `clGetDeviceInfo` | 枚举设备、查任意设备项 | — |
| `clCreateContext` / `clCreateCommandQueue` | 自建上下文与队列（多队列时用） | `clReleaseCommandQueue` / `clReleaseContext` |
| `clCreateProgramWithSource` / `clBuildProgram` / `clGetProgramBuildInfo` | 编译源码、取编译日志 | `clReleaseProgram` |
| `clCreateKernel` / `clSetKernelArg` / `clGetKernelWorkGroupInfo` | 建内核、设参数、查工作组上限 | `clReleaseKernel` |
| `clCreateBuffer` | 分配显存 | `clReleaseMemObject` |
| `clEnqueueWriteBuffer` / `clEnqueueReadBuffer` / `clEnqueueCopyBuffer` | 上传、下载、显存间拷贝 | 内置排队，无需释放 |
| `clEnqueueNDRangeKernel` / `clFinish` | 启动与同步 | — |

### 3.2 GpuContext

| 函数 | 说明 | 示例 |
|---|---|---|
| `bool init(int device_index)` | 按序号从 AMD GPU 列表里选设备，建上下文与命令队列，并缓存 `GpuInfo`。失败返回 false 且已打印原因。重复调用会先释放上一轮的句柄 | `GpuContext gpu; if (!gpu.init(0)) { return 1; }` |
| `const GpuInfo& info() const` | 返回设备信息快照的只读引用，不重复查询 | `std::printf("%s\n", gpu.info().device_name.c_str());` |
| `GpuProgram build(const std::string& source, const std::string& options = "")` | 编译一段 OpenCL C 源码，失败时打印驱动编译日志并返回 `prog == nullptr` 的空对象。`options` 直接透传给驱动，如 `"-cl-fast-relaxed-math"` | `GpuProgram p = gpu.build(V_SOURCE, "-cl-fast-relaxed-math");` |
| `GpuKernel kernel(const GpuProgram& program, const char* name)` | 按内核函数名取出句柄，找不到时打印原因并终止进程 | `GpuKernel k = gpu.kernel(p, "saxpy");` |
| `GpuBuffer buffer(std::size_t bytes, cl_mem_flags flags)` | 分配显存，`flags` 取 `CL_MEM_READ_WRITE`/`CL_MEM_READ_ONLY`/`CL_MEM_WRITE_ONLY`。分配失败打印原因并终止，不会返回空缓冲区 | `GpuBuffer d = gpu.buffer(n * sizeof(float), CL_MEM_READ_WRITE);` |
| `void write(const GpuBuffer& buf, const void* host, std::size_t bytes)` | 阻塞式上传。调用返回时数据已可用 | `gpu.write(d, x.data(), bytes);` |
| `void read(const GpuBuffer& buf, void* host, std::size_t bytes)` | 阻塞式下载，隐含一次同步 | `gpu.read(d, y.data(), bytes);` |
| `void set_arg(const GpuKernel&, cl_uint index, const GpuBuffer& arg)` | 绑定显存参数 | `gpu.set_arg(k, 0, d);` |
| `void set_arg(const GpuKernel&, cl_uint index, cl_uint arg)` | 绑定无符号整数参数 | `gpu.set_arg(k, 3, static_cast<cl_uint>(n));` |
| `void set_arg(const GpuKernel&, cl_uint index, cl_int arg)` | 绑定有符号整数参数 | `gpu.set_arg(k, 2, static_cast<cl_int>(-1));` |
| `void set_arg(const GpuKernel&, cl_uint index, float arg)` | 绑定单精度浮点参数 | `gpu.set_arg(k, 2, 2.5f);` |
| `void run(const GpuKernel&, std::size_t global, std::size_t local = 256)` | 一维启动，`global` 自动向上取整到 `local` 的整数倍 | `gpu.run(k, n, 256);` |
| `void run2d(const GpuKernel&, std::size_t gx, std::size_t gy, std::size_t lx, std::size_t ly)` | 二维启动，`(gx, gy)` 对应 `get_global_id(0)`、`get_global_id(1)`，两个维度都自动向上取整 | `gpu.run2d(k, n, m, 16, 16);` |
| `std::size_t kernel_max_workgroup(const GpuKernel&) const` | 查该内核在本设备的本地工作组上限，用来给 `local` 封顶 | `const auto cap = gpu.kernel_max_workgroup(k);` |
| `void finish()` | 等待已入队任务全部完成。计时和读回前必须调用 | `gpu.finish();` |
| `cl_command_queue queue() const` | 暴露命令队列句柄 | `g_cl.clEnqueueCopyBuffer(gpu.queue(), a.mem, b.mem, 0, 0, bytes, 0, nullptr, nullptr);` |
| `cl_device_id device() const` | 暴露设备句柄 | `g_cl.clGetDeviceInfo(gpu.device(), CL_DEVICE_NAME, ...);` |
| `cl_context context() const` | 暴露上下文句柄 | `g_cl.clCreateBuffer(gpu.context(), CL_MEM_READ_WRITE, bytes, nullptr, &err);` |

### 3.3 资源对象

`GpuBuffer`、`GpuProgram`、`GpuKernel` 都是只许移动、不许拷贝的轻量句柄，析构时自动 `clRelease*`：

| 类型 | 公开成员 | 说明 |
|---|---|---|
| `GpuBuffer` | `cl_mem mem`、`std::size_t bytes` | `bytes` 是分配时记录的大小，方便上层算校验长度 |
| `GpuProgram` | `cl_program prog` | 一个程序可含多个内核函数，`nullptr` 表示编译失败 |
| `GpuKernel` | `cl_kernel kern` | `nullptr` 表示取内核失败，实际取不到时进程已经退出 |

使用规则：可以直接 `return` 或放进 `std::vector`；不能 `GpuBuffer b = a;`（编译期就报错，杜绝双重释放）；转移所有权用 `std::move`。

`GpuContext` 相反，既不能拷贝也不能移动，析构时释放命令队列和上下文。

### 3.4 GpuInfo

| 字段 | 含义 | 字段 | 含义 |
|---|---|---|---|
| `platform_name` | 平台名 | `compute_units` | 计算单元数 |
| `platform_vendor` | 平台厂商 | `max_clock_mhz` | 最高频率 |
| `platform_version` | 平台版本 | `max_work_group` | 全局最大工作组 |
| `device_name` | 设备名 | `cacheline` | 全局内存缓存行字节数 |
| `device_vendor` | 设备厂商 | `global_mem` | 全局内存字节数 |
| `device_version` | 设备版本 | `local_mem` | 本地内存字节数 |
| `driver_version` | 驱动版本 | `max_alloc` | 单次最大分配 |
| `opencl_c_version` | OpenCL C 版本 | `type` | 设备类型位掩码 |
| `extensions` | 扩展列表 | `unified_memory` | 是否与主机共享内存 |
| — | — | `fp64` | 是否支持双精度 |

### 3.5 主机侧辅助函数

| 函数 | 说明 | 示例 |
|---|---|---|
| `std::string format_bytes(cl_ulong bytes)` | 字节数转易读容量 | `format_bytes(gpu.info().global_mem)` → `"6.22 GB"` |
| `std::string format_count(std::size_t value)` | 整数加千位分隔符 | `format_count(16777216)` → `"16,777,216"` |

### 3.6 一段完整的调用序列

```cpp
// 编译 -> 取内核 -> 分配 -> 上传 -> 设参 -> 启动 -> 同步 -> 下载。
GpuProgram program = gpu.build(V_SOURCE);
GpuKernel kernel = gpu.kernel(program, "saxpy");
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
```

### 3.7 参数类型对照

| 内核里的形参 | `set_arg` 传什么 | 注意 |
|---|---|---|
| `__global const float*` / `__global float*` | `GpuBuffer` | 只传缓冲区，指针地址由运行时算 |
| `unsigned int` | `static_cast<cl_uint>(n)` | 不转会有歧义重载 |
| `int` | `cl_int` 值 | 和 unsigned 不是同一个重载 |
| `float` | `float` 字面量 | 双精度常量记得带 `f` |

参数个数、顺序、类型必须与内核签名严格一致。对不上时驱动返回 `CL_INVALID_ARG_SIZE` 之类的错误，`cl_check` 会直接打印并终止。

### 3.8 接口契约：保护什么，不保护什么

AMDC 的定位是"让调用方只面向接口，就能用上 AMD 的算力"。所以接口的取舍很明确：**能在接口层挡掉的错误一律挡掉，挡不掉的用最短路径暴露出来，并写清楚责任归属。**

**接口替你做的事**

| 保护 | 具体行为 |
|---|---|
| 资源泄漏 | 四大对象析构自动 `clRelease*`，任何 `return` 路径都不漏显存 |
| 双重释放 | 删除拷贝构造与拷贝赋值，只留移动，编译期拦截 |
| 参数传错大小 | `set_arg` 按类型分重载，函数指针只有一种正确写法，不会把 `int` 当 `float` 传 |
| 启动尺寸越界 | `run` 与 `run2d` 都把每个维度向上取整到 local 的整数倍，不会因为余数丢线程 |
| 错误静默传播 | `cl_check` 打印中文原因后终止，不返回半成品结果 |
| 编译失败无提示 | `build` 失败时把驱动编译日志整段打出来，含行号 |
| 环境缺失 | `cl_load_library` 依次尝试三个库路径，任一成功即可用 |

**接口不管、由调用方负责的事**

| 责任 | 说明 | 怎么避免 |
|---|---|---|
| 内核签名一致 | 参数个数、顺序、类型不做校验 | 内核与 `set_arg` 紧挨着写，改一个就改另一个 |
| 越界读写 | `write`/`read` 信任你给的 `bytes`，不裁剪不清零 | 用 `GpuBuffer::bytes` 做长度来源 |
| 工作组合法性 | `local` 不能超过设备上限，归约内核还要求它是 2 的幂 | `kernel_max_workgroup` 先查再定 |
| 同步时机 | 只有 `finish`/`read` 会同步，入队不代表算完 | 读回前 `finish`，计时末尾只同步一次 |
| 线程安全 | 一个 `GpuContext` 内含单队列，不支持多线程同时入队 | 每线程一个 `GpuContext`，或加锁串行化 |
| 对象存活期 | 缓冲区必须比上下文先析构 | `GpuContext` 声明在所有缓冲区之前 |

**保留灵活性的三个口子**

1. `queue()`、`device()`、`context()` 交出原生句柄，需要 `clEnqueueCopyBuffer`、自定义事件、多队列这类高级能力时不用改库。
2. `g_cl` 暴露整张函数指针表，凡是本项目没封装的原生 API 都能直接调。
3. `build` 的 `options` 直接透传驱动，想开 `-cl-fast-relaxed-math`、`-cl-mad-enable` 不用改库代码。

设计上刻意避免了两件事：**不做隐藏的自动同步**（否则性能不可预期），**不引入异常**（错误一律快速失败并打印，和上层的异常设置互不干扰）。如果你要的是"错了就降级、继续算"，那就该在上层包一层重试逻辑，而不是让底层吞掉错误。

---

## 四、内置内核怎么用

[kernels.h](kernels.h) 里的内核是一段 OpenCL C 源码，编译一次就能用：

```cpp
GpuProgram program = gpu.build(V_KERNEL_SOURCE);
GpuKernel kern = gpu.kernel(program, "saxpy4");
```

| 内核 | 参数 | 启动方式 |
|---|---|---|
| `saxpy` / `saxpy4` | 两个缓冲区、缩放系数、元素数 | `run(k, n, 256)`，`saxpy4` 传 `n / 4` |
| `vec_add` / `vec_add4` | 三个缓冲区、元素数 | `run(k, n, 256)` |
| `gemm` | 三个缓冲区、方阵边长 | `run2d(k, n, n, 16, 16)` |
| `reduce_partial` / `reduce_partial4` | 输入、部分和缓冲区、元素数 | `run(k, groups * 256, 256)` |
| `reduce_final` | 部分和缓冲区、输出、部分和个数 | `run(k, 256, 256)` |
| `dot_partial` / `dot_partial4` | 两个输入、部分和缓冲区、元素数 | `run(k, groups * 256, 256)` |
| `math_map` / `math_map4` | 输入、输出、元素数 | `run(k, n, 256)` |
| `monte_carlo_pi` | 计数器、种子、每项采样数 | `run(k, items, 256)` |
| `zero_uint` | 计数器 | `run(k, 1, 1)` |
| `heat_step` | 源、目标、宽、高、系数 | `run2d(k, nx, ny, 16, 16)` |

归约要跑两段，第一段每个工作组产出一个部分和，第二段再把这几十上百个部分和加成一个标量：

```cpp
// 第一次启动：groups 个工作组各自扫一段输入。
gpu.set_arg(partial_k, 0, dev_in);
gpu.set_arg(partial_k, 1, dev_partial);
gpu.set_arg(partial_k, 2, static_cast<cl_uint>(n / 4));
gpu.run(partial_k, groups * 256, 256);
// 第二次启动：一个工作组把部分和加完。
gpu.set_arg(final_k, 0, dev_partial);
gpu.set_arg(final_k, 1, dev_out);
gpu.set_arg(final_k, 2, static_cast<cl_uint>(groups));
gpu.run(final_k, 256, 256);
gpu.finish();
```

热传导是两个缓冲区交替读写，每一步的输出就是下一步的输入，交换句柄即可，不用整块拷贝：

```cpp
for (int step = 0; step < steps; ++step) {
    gpu.set_arg(kern, 0, dev_a);
    gpu.set_arg(kern, 1, dev_b);
    gpu.run2d(kern, nx, ny, 16, 16);
    std::swap(dev_a, dev_b);
}
gpu.finish();
```

蒙特卡洛用原子加把结果累计到一个全局计数器，所以每次测量前要先清零，否则预热阶段的计数会留在里面：

```cpp
gpu.run(zero_k, 1, 1);
gpu.run(mc_k, items, 256);
gpu.finish();
gpu.read(dev_hits, &hits, sizeof(cl_uint));
```

三条硬约束：归约内核的 `local` 必须是 2 的幂且不超过 256；`gemm` 只做方阵，边长最好是 16 的倍数；`heat_step` 不改边界，要求宽高都不小于 3。

---

## 五、写自己的内核

内核就是一段 OpenCL C 源码，放在原始字符串里，跟程序一起编译。几条硬约定：

1. **每个工作项负责一个输出元素**，开头加边界判断：`if (i < n)`。`run` 会把 global 向上取整，多出来的工作项必须自己退出。
2. **一维内核的工作组用 256**。本机 6 个计算单元，256 正好把它们喂满；太小调度开销占比高，太大受 `CL_DEVICE_MAX_WORK_GROUP_SIZE` 限制。
3. **二维内核用 16×16**。矩阵乘法按 16×16 的块切，配合 `__local` 内存摊薄全局访存。
4. **循环上限用参数传**，不要把规模写死在源码里，否则改规模就要重新编译。

一个典型的分块矩阵乘法骨架：

```cpp
__kernel void gemm(__global const float* A, __global const float* B, __global float* C,
                   const unsigned int n) {
    // 16x16 工作组负责一个 16x16 的输出块。
    const unsigned int tx = get_local_id(0);
    const unsigned int ty = get_local_id(1);
    const unsigned int row = get_group_id(1) * 16 + ty;
    const unsigned int col = get_group_id(0) * 16 + tx;
    __local float tile_a[16][16];
    __local float tile_b[16][16];
    float acc = 0.0f;
    const unsigned int tiles = (n + 15) / 16;
    for (unsigned int t = 0; t < tiles; ++t) {
        // K 方向每轮搬一块进局部内存，块内所有工作项复用。
        const unsigned int ka = t * 16 + tx;
        const unsigned int kb = t * 16 + ty;
        tile_a[ty][tx] = (row < n && ka < n) ? A[row * n + ka] : 0.0f;
        tile_b[ty][tx] = (kb < n && col < n) ? B[kb * n + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (unsigned int k = 0; k < 16; ++k) {
            acc += tile_a[ty][k] * tile_b[k][tx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < n && col < n) {
        C[row * n + col] = acc;
    }
}
```

启动方式：

```cpp
gpu.set_arg(kernel, 0, dev_a);
gpu.set_arg(kernel, 1, dev_b);
gpu.set_arg(kernel, 2, dev_c);
gpu.set_arg(kernel, 3, static_cast<cl_uint>(n));
gpu.run2d(kernel, n, n, 16, 16);
```

注意 `run2d` 的前两个参数是 `(x, y)`，也就是 `(列方向, 行方向)`，和内核里 `get_global_id(0/1)` 的编号一致。

---

## 六、计时：这一步最容易测错

核显会把频率降下来省电，启动一次就同步一次的话，显卡一直停在低频，测出来的吞吐可能只有稳态的一半。

正确做法三步：

```cpp
// 一、预热几轮，让显卡退出低频状态，预热不计时。
for (int i = 0; i < 3; ++i) {
    gpu.run(kernel, n, 256);
}
gpu.finish();

// 二、连续入队，中间不等待，让队列自己跑满。
const auto begin = std::chrono::steady_clock::now();
for (int i = 0; i < repeat; ++i) {
    gpu.run(kernel, n, 256);
}
// 三、只在最后同步一次，总时间除以次数才是持续吞吐。
gpu.finish();
const double ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - begin).count() / repeat;
```

同样的代码，改前改后在这台机器上的 SAXPY 带宽能差一倍，差的不是算法，是频率状态。另外要注意，像 `saxpy` 这种会把结果写回输入的内核，连续计时会让数据不断累加，吞吐可以测，但校验必须单独跑一次干净的。

---

## 七、把结果算对：校验习惯

GPU 代码最危险的失败方式不是崩，而是安静地算出错数。建议每个内核都配一份 CPU 参考实现：

```cpp
// 拿 CPU 结果做基准，按相对误差比，容差按数据类型给。
double max_rel = 0.0;
for (std::size_t i = 0; i < n; ++i) {
    const double ref = static_cast<double>(cpu[i]);
    const double got = static_cast<double>(gpu_result[i]);
    const double rel = std::fabs(ref - got) / (std::fabs(ref) + 1e-12);
    max_rel = std::max(max_rel, rel);
}
std::printf("[校验] 最大相对误差 %.3e\n", max_rel);
```

几条经验值：

- 逐元素浮点运算，容差 `1e-5` 到 `1e-4`。
- 矩阵乘这类累加长的，容差放到 `2e-4`。
- 求和、点积的求和顺序和 CPU 不同，按相对误差比，不要按绝对误差。
- 输出里出现 NaN 或 Inf 一律判失败，不要放过。
- 蒙特卡洛按统计误差判，比如 `pi = 4 * hits / samples`，标准差是 `4 * sqrt(p * (1 - p) / N)`，偏差超过八倍标准差才算错。

---

## 八、出错时看哪里

| 现象 | 原因与处理 |
|---|---|
| `cl_load_library()` 返回 false | 驱动没装，或者不是 AMD 显卡；先确认 `OpenCL.dll` 和 `amdocl64.dll` 在不在 |
| `gpu.init()` 失败 | 没有 AMD 的 OpenCL 平台，或者设备序号越界；错误信息里会列出所有可用的 AMD 设备 |
| `build` 返回空程序 | 内核语法错误，驱动日志会直接打印出来，看行号 |
| `CL_INVALID_WORK_GROUP_SIZE` | 本地工作组超过上限，用 `kernel_max_workgroup` 查一下再定 |
| `CL_INVALID_ARG_SIZE` | `set_arg` 的类型和内核形参不匹配，检查是否漏了 `static_cast<cl_uint>` |
| 结果全零或部分零 | 忘了 `gpu.finish()` 就读回，或者边界判断写错导致提前返回 |
| 结果随机错乱 | 多个内核共享同一缓冲区却没有同步，或者容器在入队后重新分配了内存 |
| 归约结果偏小 | 本地工作组不是 2 的幂，树形归约漏了元素 |

统一错误处理入口是 `cl_check(err, "上下文说明")`：出错时打印 `cl_error_text` 翻好的中文原因，然后终止进程。自己写代码时，凡是返回 `cl_int` 的调用都建议套一层。

---

## 九、当前边界

知道短板，才能判断什么时候该换成 ROCm/HIP：

- **只支持 Windows**。加载走 `LoadLibrary`，要上 Linux 只需把 `cl_runtime.cpp` 换成 `dlopen`，接口层不用动。
- **没有离线编译**。内核每次启动都在运行时编译，几十毫秒的编译开销对交互式程序可以接受，对毫秒级任务就偏重。
- **单命令队列**。所有任务串行入队，没有多流并发，也没法用事件做跨流依赖。
- **没有库级算子**。GEMM 是教学级实现，本机 1024³ 约 330 GFLOPS；rocBLAS 在这块核显上还能再高，差距在寄存器分块、按形状选内核和更激进的向量化。
- **只覆盖单精度**。核显的 FP64 吞吐远低于 FP32，本层没做双精度路径。

---

## 十、从这里往哪走

1. 照着第二节把 saxpy 例子编译通过，改成你想要的计算。
2. 需要矩阵、归约、热传导这些现成内核，直接 include [kernels.h](kernels.h)，不用重写。
3. 想追性能，优先补多队列与事件：算力瓶颈往往不在单个内核，而在排队和同步方式。
4. 想跨平台，先把 `cl_runtime.cpp` 的加载换成 `dlopen`，再把文件路径候选换成 `libOpenCL.so.1`。

> © 2026 谙弆悕博士（Ailan Anjuxi），All rights reserved.
