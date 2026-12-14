#pragma once
// GPU 上下文封装：把平台、设备、上下文、命令队列、程序、缓冲区、内核串起来，
// 上层的算子只关心"分配内存、设参数、启动内核"这几步，不用反复写 OpenCL 样板代码。

#include <cstddef>
#include <cstdint>
#include <string>

#include "cl_runtime.h"

// 设备关键信息汇总，info 命令与基准测试头部都用它打印。
struct GpuInfo {
    std::string platform_name;
    std::string platform_vendor;
    std::string platform_version;
    std::string device_name;
    std::string device_vendor;
    std::string device_version;
    std::string driver_version;
    std::string opencl_c_version;
    std::string extensions;
    cl_uint compute_units = 0;
    cl_uint max_clock_mhz = 0;
    cl_uint max_work_group = 0;
    cl_uint cacheline = 0;
    cl_ulong global_mem = 0;
    cl_ulong local_mem = 0;
    cl_ulong max_alloc = 0;
    cl_device_type type = 0;
    bool unified_memory = false;
    bool fp64 = false;
};

// 缓冲区包装，超出作用域自动释放显存。
struct GpuBuffer {
    cl_mem mem = nullptr;
    std::size_t bytes = 0;
    GpuBuffer() = default;
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    GpuBuffer(GpuBuffer&& other) noexcept : mem(other.mem), bytes(other.bytes) {
        other.mem = nullptr;
        other.bytes = 0;
    }
    GpuBuffer& operator=(GpuBuffer&& other) noexcept {
        if (this != &other) {
            if (mem != nullptr) {
                g_cl.clReleaseMemObject(mem);
            }
            mem = other.mem;
            bytes = other.bytes;
            other.mem = nullptr;
            other.bytes = 0;
        }
        return *this;
    }
    ~GpuBuffer() {
        if (mem != nullptr) {
            g_cl.clReleaseMemObject(mem);
        }
    }
};

// 程序包装，一个程序里可以包含多个内核函数。
struct GpuProgram {
    cl_program prog = nullptr;
    GpuProgram() = default;
    GpuProgram(const GpuProgram&) = delete;
    GpuProgram& operator=(const GpuProgram&) = delete;
    GpuProgram(GpuProgram&& other) noexcept : prog(other.prog) { other.prog = nullptr; }
    GpuProgram& operator=(GpuProgram&& other) noexcept {
        if (this != &other) {
            if (prog != nullptr) {
                g_cl.clReleaseProgram(prog);
            }
            prog = other.prog;
            other.prog = nullptr;
        }
        return *this;
    }
    ~GpuProgram() {
        if (prog != nullptr) {
            g_cl.clReleaseProgram(prog);
        }
    }
};

// 内核包装，持有创建出来的内核对象。
struct GpuKernel {
    cl_kernel kern = nullptr;
    GpuKernel() = default;
    GpuKernel(const GpuKernel&) = delete;
    GpuKernel& operator=(const GpuKernel&) = delete;
    GpuKernel(GpuKernel&& other) noexcept : kern(other.kern) { other.kern = nullptr; }
    GpuKernel& operator=(GpuKernel&& other) noexcept {
        if (this != &other) {
            if (kern != nullptr) {
                g_cl.clReleaseKernel(kern);
            }
            kern = other.kern;
            other.kern = nullptr;
        }
        return *this;
    }
    ~GpuKernel() {
        if (kern != nullptr) {
            g_cl.clReleaseKernel(kern);
        }
    }
};

// 显卡计算上下文，所有算子的入口。
class GpuContext {
public:
    GpuContext() = default;
    // 上下文与命令队列必须由本类释放，否则每建一次就漏一份驱动资源。
    ~GpuContext();
    // 内部持有原生句柄，拷贝会变成双重释放，直接禁掉。
    GpuContext(const GpuContext&) = delete;
    GpuContext& operator=(const GpuContext&) = delete;

    // 初始化指定序号的设备，返回 false 表示初始化失败。
    bool init(int device_index);

    // 返回设备信息快照。
    const GpuInfo& info() const { return info_; }

    // 编译内核源码，编译失败时会打印驱动日志并返回空程序对象。
    GpuProgram build(const std::string& source, const std::string& options = "");

    // 从已编译的程序里取出指定名称的内核。
    GpuKernel kernel(const GpuProgram& program, const char* name);

    // 分配显存，返回带自动释放能力的缓冲区。
    GpuBuffer buffer(std::size_t bytes, cl_mem_flags flags);

    // 主机到设备、设备到主机的阻塞拷贝。
    void write(const GpuBuffer& buf, const void* host, std::size_t bytes);
    void read(const GpuBuffer& buf, void* host, std::size_t bytes);

    // 设置内核参数，按参数类型分几个重载，避免用错大小。
    void set_arg(const GpuKernel& kern, cl_uint index, const GpuBuffer& arg);
    void set_arg(const GpuKernel& kern, cl_uint index, cl_uint arg);
    void set_arg(const GpuKernel& kern, cl_uint index, cl_int arg);
    void set_arg(const GpuKernel& kern, cl_uint index, float arg);

    // 一维与二维启动，global 会自动向上取整到 local 的整数倍。
    void run(const GpuKernel& kern, std::size_t global, std::size_t local = 256);
    void run2d(const GpuKernel& kern, std::size_t gx, std::size_t gy, std::size_t lx, std::size_t ly);

    // 查询内核在某设备上的最大工作组大小，用来给 local 尺寸封顶。
    std::size_t kernel_max_workgroup(const GpuKernel& kern) const;

    // 等待队列里所有任务完成。
    void finish();

    cl_command_queue queue() const { return queue_; }
    cl_device_id device() const { return device_; }
    cl_context context() const { return ctx_; }

private:
    // 读取设备信息并缓存，避免每次都查一遍。
    void collect_info(cl_platform_id platform);

    GpuInfo info_;
    cl_platform_id platform_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
};

// 把字节数格式化成易读的容量字符串，例如 "6.22 GB"。
std::string format_bytes(cl_ulong bytes);

// 把整数加上千位分隔符，例如 16777216 变成 "16,777,216"。
std::string format_count(std::size_t value);
