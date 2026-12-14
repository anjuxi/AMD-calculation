// GPU 上下文封装实现：设备枚举、上下文创建、程序编译、缓冲区与内核调度都在这里。

#include "gpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// 驱动内部的异步错误会通过这个回调抛上来，直接打印出来便于排查。
static void CL_API_CALL context_error_cb(const char* errinfo, const void*, std::size_t, void*) {
    std::fprintf(stderr, "[驱动提示] %s\n", errinfo != nullptr ? errinfo : "(空)");
}

// 读取平台字符串信息，返回去掉结尾零字节的字符串。
static std::string platform_string(cl_platform_id platform, cl_platform_info param) {
    std::size_t size = 0;
    if (g_cl.clGetPlatformInfo(platform, param, 0, nullptr, &size) != CL_SUCCESS || size == 0) {
        return std::string();
    }
    std::string out(size, '\0');
    g_cl.clGetPlatformInfo(platform, param, size, out.data(), nullptr);
    while (!out.empty() && out.back() == '\0') {
        out.pop_back();
    }
    return out;
}

// 读取设备字符串信息，返回去掉结尾零字节的字符串。
static std::string device_string(cl_device_id device, cl_device_info param) {
    std::size_t size = 0;
    if (g_cl.clGetDeviceInfo(device, param, 0, nullptr, &size) != CL_SUCCESS || size == 0) {
        return std::string();
    }
    std::string out(size, '\0');
    g_cl.clGetDeviceInfo(device, param, size, out.data(), nullptr);
    while (!out.empty() && out.back() == '\0') {
        out.pop_back();
    }
    return out;
}

// 判断一个平台是不是 AMD 的。本项目只做 AMD 显卡加速，别的 OpenCL 平台一律跳过，
// 否则设备序号可能落到 Intel 或 NVIDIA 的设备上，测出来的数字没有意义。
static bool is_amd_platform(cl_platform_id platform) {
    const std::string vendor = platform_string(platform, CL_PLATFORM_VENDOR);
    const std::string name = platform_string(platform, CL_PLATFORM_NAME);
    return vendor.find("AMD") != std::string::npos || vendor.find("Advanced Micro Devices") != std::string::npos ||
           name.find("AMD") != std::string::npos;
}

std::string format_bytes(cl_ulong bytes) {
    // 容量按 GB、MB、KB 分级显示，保留合适的小数位。
    char buf[64] = {};
    const double value = static_cast<double>(bytes);
    if (bytes >= (1ull << 30)) {
        std::snprintf(buf, sizeof(buf), "%.2f GB", value / 1073741824.0);
    } else if (bytes >= (1ull << 20)) {
        std::snprintf(buf, sizeof(buf), "%.1f MB", value / 1048576.0);
    } else if (bytes >= 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.1f KB", value / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return std::string(buf);
}

std::string format_count(std::size_t value) {
    // 从右往左每三位插一个逗号，大数字看起来更直观。
    std::string raw = std::to_string(value);
    std::string out;
    int counter = 0;
    for (int i = static_cast<int>(raw.size()) - 1; i >= 0; --i) {
        out.push_back(raw[static_cast<std::size_t>(i)]);
        ++counter;
        if (counter == 3 && i > 0) {
            out.push_back(',');
            counter = 0;
        }
    }
    std::string reversed(out.rbegin(), out.rend());
    return reversed;
}

GpuContext::~GpuContext() {
    // 释放顺序必须是先队列后上下文，反过来驱动会报非法句柄。
    if (queue_ != nullptr) {
        g_cl.clReleaseCommandQueue(queue_);
        queue_ = nullptr;
    }
    if (ctx_ != nullptr) {
        g_cl.clReleaseContext(ctx_);
        ctx_ = nullptr;
    }
}

bool GpuContext::init(int device_index) {
    // 重复初始化时先把上一轮的句柄放掉，避免上下文泄漏。
    if (queue_ != nullptr) {
        g_cl.clReleaseCommandQueue(queue_);
        queue_ = nullptr;
    }
    if (ctx_ != nullptr) {
        g_cl.clReleaseContext(ctx_);
        ctx_ = nullptr;
    }
    cl_uint platform_count = 0;
    cl_check(g_cl.clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs");
    if (platform_count == 0) {
        std::fprintf(stderr, "[错误] 系统里没有可用的 OpenCL 平台。\n");
        return false;
    }
    std::vector<cl_platform_id> platforms(platform_count, nullptr);
    g_cl.clGetPlatformIDs(platform_count, platforms.data(), nullptr);

    // 只收集 AMD 平台上的 GPU 设备，摊平成一张列表，用户给的序号直接对应这张表。
    std::vector<cl_device_id> devices;
    std::vector<cl_platform_id> owners;
    for (cl_platform_id platform : platforms) {
        if (!is_amd_platform(platform)) {
            continue;
        }
        cl_uint device_count = 0;
        if (g_cl.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count) != CL_SUCCESS ||
            device_count == 0) {
            continue;
        }
        std::vector<cl_device_id> found(device_count, nullptr);
        g_cl.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, device_count, found.data(), nullptr);
        for (cl_device_id device : found) {
            devices.push_back(device);
            owners.push_back(platform);
        }
    }
    if (devices.empty()) {
        std::fprintf(stderr, "[错误] 没有找到 AMD 的 OpenCL 设备，请确认显卡驱动正常！\n");
        return false;
    }
    if (device_index < 0 || static_cast<std::size_t>(device_index) >= devices.size()) {
        std::fprintf(stderr, "[错误] 设备序号 %d 越界，当前可用的 AMD 设备共 %llu 个：\n", device_index,
                     static_cast<unsigned long long>(devices.size()));
        for (std::size_t i = 0; i < devices.size(); ++i) {
            std::fprintf(stderr, "  [%llu] %s\n", static_cast<unsigned long long>(i),
                         device_string(devices[i], CL_DEVICE_NAME).c_str());
        }
        return false;
    }

    device_ = devices[static_cast<std::size_t>(device_index)];
    platform_ = owners[static_cast<std::size_t>(device_index)];
    cl_int err = CL_SUCCESS;
    ctx_ = g_cl.clCreateContext(nullptr, 1, &device_, context_error_cb, nullptr, &err);
    cl_check(err, "clCreateContext");
    queue_ = g_cl.clCreateCommandQueue(ctx_, device_, 0, &err);
    cl_check(err, "clCreateCommandQueue");
    collect_info(platform_);
    return true;
}

void GpuContext::collect_info(cl_platform_id platform) {
    // 平台与设备的全部字段一次性读出来，后面打印和调度都用这份缓存。
    info_.platform_name = platform_string(platform, CL_PLATFORM_NAME);
    info_.platform_vendor = platform_string(platform, CL_PLATFORM_VENDOR);
    info_.platform_version = platform_string(platform, CL_PLATFORM_VERSION);
    info_.device_name = device_string(device_, CL_DEVICE_NAME);
    info_.device_vendor = device_string(device_, CL_DEVICE_VENDOR);
    info_.device_version = device_string(device_, CL_DEVICE_VERSION);
    info_.driver_version = device_string(device_, CL_DEVICE_DRIVER_VERSION);
    info_.opencl_c_version = device_string(device_, CL_DEVICE_OPENCL_C_VERSION);
    info_.extensions = device_string(device_, CL_DEVICE_EXTENSIONS);

    g_cl.clGetDeviceInfo(device_, CL_DEVICE_TYPE, sizeof(info_.type), &info_.type, nullptr);
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(info_.compute_units), &info_.compute_units, nullptr);
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(info_.max_clock_mhz), &info_.max_clock_mhz, nullptr);
    std::size_t max_work_group = 0;
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_work_group), &max_work_group, nullptr);
    info_.max_work_group = static_cast<cl_uint>(max_work_group);
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(info_.global_mem), &info_.global_mem, nullptr);
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(info_.local_mem), &info_.local_mem, nullptr);
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(info_.max_alloc), &info_.max_alloc, nullptr);
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE, sizeof(info_.cacheline), &info_.cacheline, nullptr);

    cl_bool unified = CL_FALSE;
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr);
    info_.unified_memory = (unified == CL_TRUE);

    cl_device_type type = 0;
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_TYPE, sizeof(type), &type, nullptr);
    info_.type = type;

    cl_bitfield fp64 = 0;
    g_cl.clGetDeviceInfo(device_, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64), &fp64, nullptr);
    info_.fp64 = (fp64 != 0);
}

GpuProgram GpuContext::build(const std::string& source, const std::string& options) {
    const char* text = source.c_str();
    const std::size_t length = source.size();
    cl_int err = CL_SUCCESS;
    cl_program program = g_cl.clCreateProgramWithSource(ctx_, 1, &text, &length, &err);
    cl_check(err, "clCreateProgramWithSource");

    err = g_cl.clBuildProgram(program, 1, &device_, options.empty() ? nullptr : options.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
        // 编译失败时把驱动的完整日志打出来，内核里的语法问题一眼就能看到。
        std::size_t log_size = 0;
        g_cl.clGetProgramBuildInfo(program, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::string log(log_size, '\0');
        if (log_size > 0) {
            g_cl.clGetProgramBuildInfo(program, device_, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
        }
        std::fprintf(stderr, "[错误] OpenCL 内核编译失败（%s）：\n%s\n", cl_error_text(err), log.c_str());
        g_cl.clReleaseProgram(program);
        return GpuProgram{};
    }
    GpuProgram out;
    out.prog = program;
    return out;
}

GpuKernel GpuContext::kernel(const GpuProgram& program, const char* name) {
    cl_int err = CL_SUCCESS;
    cl_kernel kern = g_cl.clCreateKernel(program.prog, name, &err);
    if (err != CL_SUCCESS) {
        std::fprintf(stderr, "[错误] 创建内核 %s 失败：%s。\n", name, cl_error_text(err));
        std::exit(1);
    }
    GpuKernel out;
    out.kern = kern;
    return out;
}

GpuBuffer GpuContext::buffer(std::size_t bytes, cl_mem_flags flags) {
    cl_int err = CL_SUCCESS;
    cl_mem mem = g_cl.clCreateBuffer(ctx_, flags, bytes, nullptr, &err);
    cl_check(err, "clCreateBuffer");
    GpuBuffer out;
    out.mem = mem;
    out.bytes = bytes;
    return out;
}

void GpuContext::write(const GpuBuffer& buf, const void* host, std::size_t bytes) {
    cl_check(g_cl.clEnqueueWriteBuffer(queue_, buf.mem, CL_TRUE, 0, bytes, host, 0, nullptr, nullptr),
             "clEnqueueWriteBuffer");
}

void GpuContext::read(const GpuBuffer& buf, void* host, std::size_t bytes) {
    cl_check(g_cl.clEnqueueReadBuffer(queue_, buf.mem, CL_TRUE, 0, bytes, host, 0, nullptr, nullptr),
             "clEnqueueReadBuffer");
}

void GpuContext::set_arg(const GpuKernel& kern, cl_uint index, const GpuBuffer& arg) {
    cl_check(g_cl.clSetKernelArg(kern.kern, index, sizeof(cl_mem), &arg.mem), "clSetKernelArg(buffer)");
}

void GpuContext::set_arg(const GpuKernel& kern, cl_uint index, cl_uint arg) {
    cl_check(g_cl.clSetKernelArg(kern.kern, index, sizeof(cl_uint), &arg), "clSetKernelArg(uint)");
}

void GpuContext::set_arg(const GpuKernel& kern, cl_uint index, cl_int arg) {
    cl_check(g_cl.clSetKernelArg(kern.kern, index, sizeof(cl_int), &arg), "clSetKernelArg(int)");
}

void GpuContext::set_arg(const GpuKernel& kern, cl_uint index, float arg) {
    cl_check(g_cl.clSetKernelArg(kern.kern, index, sizeof(float), &arg), "clSetKernelArg(float)");
}

void GpuContext::run(const GpuKernel& kern, std::size_t global, std::size_t local) {
    // 全局尺寸必须是工作组大小的整数倍，向上取整后由内核里的边界判断兜住多余线程。
    if (local == 0) {
        local = 1;
    }
    const std::size_t rounded = ((global + local - 1) / local) * local;
    cl_check(g_cl.clEnqueueNDRangeKernel(queue_, kern.kern, 1, nullptr, &rounded, &local, 0, nullptr, nullptr),
             "clEnqueueNDRangeKernel");
}

void GpuContext::run2d(const GpuKernel& kern, std::size_t gx, std::size_t gy, std::size_t lx, std::size_t ly) {
    // 二维启动同样要对两个维度分别取整。
    if (lx == 0) {
        lx = 1;
    }
    if (ly == 0) {
        ly = 1;
    }
    const std::size_t global[2] = {((gx + lx - 1) / lx) * lx, ((gy + ly - 1) / ly) * ly};
    const std::size_t local[2] = {lx, ly};
    cl_check(g_cl.clEnqueueNDRangeKernel(queue_, kern.kern, 2, nullptr, global, local, 0, nullptr, nullptr),
             "clEnqueueNDRangeKernel(2d)");
}

std::size_t GpuContext::kernel_max_workgroup(const GpuKernel& kern) const {
    std::size_t size = 0;
    cl_check(g_cl.clGetKernelWorkGroupInfo(kern.kern, device_, CL_KERNEL_WORK_GROUP_SIZE, sizeof(size), &size, nullptr),
             "clGetKernelWorkGroupInfo");
    return size;
}

void GpuContext::finish() {
    cl_check(g_cl.clFinish(queue_), "clFinish");
}
