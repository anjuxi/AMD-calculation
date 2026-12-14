// OpenCL 动态加载实现：把 OpenCL.dll 里的函数地址解析到 g_cl 表中。
// 顺便处理一个常见坑：部分机器上 ICD 注册表项缺失，标准 OpenCL.dll 枚举不到显卡，
// 这时直接加载 AMD 驱动目录里的 amdocl64.dll 也能枚举到同一块显卡。

#include "cl_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// 动态取函数地址必然要做函数指针转换，这类告警在这里没有实际意义，直接关掉。
#pragma GCC diagnostic ignored "-Wcast-function-type"

#ifdef _WIN32
#include <windows.h>
#define LOAD_LIBRARY(name) LoadLibraryA(name)
#define GET_SYMBOL(mod, name) GetProcAddress((HMODULE)(mod), name)
#else
#error "本工具的运行时加载逻辑只为 Windows 编写，其他平台请自行改用 dlopen。"
#endif

ClApi g_cl = {};

const char* cl_error_text(cl_int err) {
    // 只覆盖工具里真会遇到的错误码，其余按数值原样输出。
    switch (err) {
        case CL_SUCCESS: return "成功";
        case CL_DEVICE_NOT_FOUND: return "未找到设备";
        case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "显存分配失败";
        case CL_OUT_OF_RESOURCES: return "设备资源不足";
        case CL_OUT_OF_HOST_MEMORY: return "主机内存不足";
        case CL_BUILD_PROGRAM_FAILURE: return "内核编译失败";
        case CL_INVALID_VALUE: return "参数取值非法";
        case CL_INVALID_PLATFORM: return "平台句柄非法";
        case CL_INVALID_DEVICE: return "设备句柄非法";
        case CL_INVALID_CONTEXT: return "上下文句柄非法";
        case CL_INVALID_MEM_OBJECT: return "内存对象非法";
        case CL_INVALID_BUILD_OPTIONS: return "编译选项非法";
        case CL_INVALID_PROGRAM: return "程序对象非法";
        case CL_INVALID_KERNEL_NAME: return "内核名称不存在";
        case CL_INVALID_KERNEL: return "内核句柄非法";
        case CL_INVALID_ARG_INDEX: return "内核参数序号越界";
        case CL_INVALID_ARG_VALUE: return "内核参数值非法";
        case CL_INVALID_ARG_SIZE: return "内核参数大小不匹配";
        default: return "未知错误";
    }
}

void cl_check(cl_int err, const char* what) {
    // 出错就直接退出，比让错误继续传播更容易定位问题。
    if (err != CL_SUCCESS) {
        std::fprintf(stderr, "[错误] %s 失败，错误码 %d（%s）。\n", what, err, cl_error_text(err));
        std::exit(1);
    }
}

// 解析一张 DLL 里的全部函数指针，任何一个缺失都算加载失败。
static bool resolve_symbols(void* module) {
    ClApi api = {};
    api.module = module;
    api.clGetPlatformIDs = (decltype(api.clGetPlatformIDs))GET_SYMBOL(module, "clGetPlatformIDs");
    api.clGetPlatformInfo = (decltype(api.clGetPlatformInfo))GET_SYMBOL(module, "clGetPlatformInfo");
    api.clGetDeviceIDs = (decltype(api.clGetDeviceIDs))GET_SYMBOL(module, "clGetDeviceIDs");
    api.clGetDeviceInfo = (decltype(api.clGetDeviceInfo))GET_SYMBOL(module, "clGetDeviceInfo");
    api.clCreateContext = (decltype(api.clCreateContext))GET_SYMBOL(module, "clCreateContext");
    api.clCreateCommandQueue = (decltype(api.clCreateCommandQueue))GET_SYMBOL(module, "clCreateCommandQueue");
    api.clCreateProgramWithSource = (decltype(api.clCreateProgramWithSource))GET_SYMBOL(module, "clCreateProgramWithSource");
    api.clBuildProgram = (decltype(api.clBuildProgram))GET_SYMBOL(module, "clBuildProgram");
    api.clGetProgramBuildInfo = (decltype(api.clGetProgramBuildInfo))GET_SYMBOL(module, "clGetProgramBuildInfo");
    api.clCreateKernel = (decltype(api.clCreateKernel))GET_SYMBOL(module, "clCreateKernel");
    api.clSetKernelArg = (decltype(api.clSetKernelArg))GET_SYMBOL(module, "clSetKernelArg");
    api.clCreateBuffer = (decltype(api.clCreateBuffer))GET_SYMBOL(module, "clCreateBuffer");
    api.clEnqueueWriteBuffer = (decltype(api.clEnqueueWriteBuffer))GET_SYMBOL(module, "clEnqueueWriteBuffer");
    api.clEnqueueReadBuffer = (decltype(api.clEnqueueReadBuffer))GET_SYMBOL(module, "clEnqueueReadBuffer");
    api.clEnqueueCopyBuffer = (decltype(api.clEnqueueCopyBuffer))GET_SYMBOL(module, "clEnqueueCopyBuffer");
    api.clEnqueueNDRangeKernel = (decltype(api.clEnqueueNDRangeKernel))GET_SYMBOL(module, "clEnqueueNDRangeKernel");
    api.clFinish = (decltype(api.clFinish))GET_SYMBOL(module, "clFinish");
    api.clReleaseKernel = (decltype(api.clReleaseKernel))GET_SYMBOL(module, "clReleaseKernel");
    api.clReleaseProgram = (decltype(api.clReleaseProgram))GET_SYMBOL(module, "clReleaseProgram");
    api.clReleaseMemObject = (decltype(api.clReleaseMemObject))GET_SYMBOL(module, "clReleaseMemObject");
    api.clReleaseCommandQueue = (decltype(api.clReleaseCommandQueue))GET_SYMBOL(module, "clReleaseCommandQueue");
    api.clReleaseContext = (decltype(api.clReleaseContext))GET_SYMBOL(module, "clReleaseContext");
    api.clGetKernelWorkGroupInfo = (decltype(api.clGetKernelWorkGroupInfo))GET_SYMBOL(module, "clGetKernelWorkGroupInfo");
    // 只要有一项没解析出来，这张表就不能用。
    const void* required[] = {
        (const void*)api.clGetPlatformIDs, (const void*)api.clGetPlatformInfo,
        (const void*)api.clGetDeviceIDs, (const void*)api.clGetDeviceInfo,
        (const void*)api.clCreateContext, (const void*)api.clCreateCommandQueue,
        (const void*)api.clCreateProgramWithSource, (const void*)api.clBuildProgram,
        (const void*)api.clGetProgramBuildInfo, (const void*)api.clCreateKernel,
        (const void*)api.clSetKernelArg, (const void*)api.clCreateBuffer,
        (const void*)api.clEnqueueWriteBuffer, (const void*)api.clEnqueueReadBuffer,
        (const void*)api.clEnqueueCopyBuffer,
        (const void*)api.clEnqueueNDRangeKernel, (const void*)api.clFinish,
        (const void*)api.clReleaseKernel, (const void*)api.clReleaseProgram,
        (const void*)api.clReleaseMemObject, (const void*)api.clReleaseCommandQueue,
        (const void*)api.clReleaseContext, (const void*)api.clGetKernelWorkGroupInfo,
    };
    for (const void* fn : required) {
        if (fn == nullptr) {
            return false;
        }
    }
    g_cl = api;
    return true;
}

bool cl_load_library(const char* preferred) {
    // 优先用调用方指定的库，然后依次尝试标准 ICD 加载器和 AMD 原生运行时。
    const char* candidates[4] = {};
    int count = 0;
    if (preferred != nullptr && preferred[0] != '\0') {
        candidates[count++] = preferred;
    }
    candidates[count++] = "OpenCL.dll";
    candidates[count++] = "C:\\Windows\\System32\\OpenCL.dll";
    candidates[count++] = "C:\\Windows\\System32\\amdocl64.dll";
    for (int i = 0; i < count; ++i) {
        void* module = LOAD_LIBRARY(candidates[i]);
        if (module == nullptr) {
            continue;
        }
        if (!resolve_symbols(module)) {
            // 符号不全说明这个库不是 OpenCL 运行时，换下一个候选。
            FreeLibrary((HMODULE)module);
            continue;
        }
        cl_uint platform_count = 0;
        if (g_cl.clGetPlatformIDs(0, nullptr, &platform_count) == CL_SUCCESS && platform_count > 0) {
            return true;
        }
        // 库能加载但枚举不到平台，通常是 ICD 没注册，继续尝试 AMD 原生库。
        FreeLibrary((HMODULE)module);
        g_cl = ClApi{};
    }
    g_cl = ClApi{};
    return false;
}
