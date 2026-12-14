#pragma once
// OpenCL 运行时接入层：只声明本工具实际用到的接口，运行时用 LoadLibrary 动态加载。
// 这样不需要安装 AMD 驱动 SDK，也不需要 OpenCL 导入库，任何装了显卡驱动的机器都能编译和运行。

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define CL_API_CALL __stdcall
#else
#define CL_API_CALL
#endif

// ---- 基础类型，与 Khronos 规范保持一致 ----
typedef std::uint32_t cl_uint;
typedef std::int32_t cl_int;
typedef std::uint64_t cl_ulong;
typedef std::int64_t cl_long;
typedef std::uint32_t cl_bool;
typedef std::uint64_t cl_bitfield;
typedef std::uint64_t cl_device_type;
typedef std::uint64_t cl_mem_flags;
typedef std::uint64_t cl_command_queue_properties;
typedef std::intptr_t cl_context_properties;
typedef cl_uint cl_platform_info;
typedef cl_uint cl_device_info;
typedef cl_uint cl_program_build_info;
typedef cl_uint cl_kernel_work_group_info;

typedef struct _cl_platform_id* cl_platform_id;
typedef struct _cl_device_id* cl_device_id;
typedef struct _cl_context* cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem* cl_mem;
typedef struct _cl_program* cl_program;
typedef struct _cl_kernel* cl_kernel;
typedef struct _cl_event* cl_event;

// ---- 返回值 ----
constexpr cl_int CL_SUCCESS = 0;
constexpr cl_int CL_DEVICE_NOT_FOUND = -1;
constexpr cl_int CL_INVALID_VALUE = -30;
constexpr cl_int CL_INVALID_PLATFORM = -32;
constexpr cl_int CL_INVALID_DEVICE = -33;
constexpr cl_int CL_INVALID_CONTEXT = -34;
constexpr cl_int CL_INVALID_MEM_OBJECT = -38;
constexpr cl_int CL_INVALID_BINARY = -42;
constexpr cl_int CL_INVALID_BUILD_OPTIONS = -43;
constexpr cl_int CL_INVALID_PROGRAM = -44;
constexpr cl_int CL_INVALID_KERNEL_NAME = -46;
constexpr cl_int CL_INVALID_KERNEL = -48;
constexpr cl_int CL_INVALID_ARG_INDEX = -49;
constexpr cl_int CL_INVALID_ARG_VALUE = -50;
constexpr cl_int CL_INVALID_ARG_SIZE = -51;
constexpr cl_int CL_BUILD_PROGRAM_FAILURE = -11;
constexpr cl_int CL_OUT_OF_RESOURCES = -5;
constexpr cl_int CL_OUT_OF_HOST_MEMORY = -6;
constexpr cl_int CL_MEM_OBJECT_ALLOCATION_FAILURE = -4;

// ---- 设备与平台查询项 ----
constexpr cl_device_type CL_DEVICE_TYPE_GPU = 1ull << 2;
constexpr cl_device_type CL_DEVICE_TYPE_ALL = 0xFFFFFFFFull;
constexpr cl_platform_info CL_PLATFORM_NAME = 0x0902;
constexpr cl_platform_info CL_PLATFORM_VENDOR = 0x0903;
constexpr cl_platform_info CL_PLATFORM_VERSION = 0x0901;
constexpr cl_platform_info CL_PLATFORM_EXTENSIONS = 0x0904;
constexpr cl_device_info CL_DEVICE_NAME = 0x102B;
constexpr cl_device_info CL_DEVICE_VENDOR = 0x102C;
constexpr cl_device_info CL_DEVICE_VERSION = 0x102F;
constexpr cl_device_info CL_DEVICE_DRIVER_VERSION = 0x102D;
constexpr cl_device_info CL_DEVICE_OPENCL_C_VERSION = 0x103D;
constexpr cl_device_info CL_DEVICE_EXTENSIONS = 0x1030;
constexpr cl_device_info CL_DEVICE_TYPE = 0x1000;
constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_device_info CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C;
constexpr cl_device_info CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_device_info CL_DEVICE_MAX_WORK_ITEM_SIZES = 0x1005;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_device_info CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010;
constexpr cl_device_info CL_DEVICE_LOCAL_MEM_SIZE = 0x1023;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE = 0x101D;
constexpr cl_device_info CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035;
constexpr cl_device_info CL_DEVICE_DOUBLE_FP_CONFIG = 0x1032;
constexpr cl_device_info CL_DEVICE_AVAILABLE = 0x1027;

// ---- 内存对象标志 ----
constexpr cl_mem_flags CL_MEM_READ_WRITE = 1ull << 0;
constexpr cl_mem_flags CL_MEM_WRITE_ONLY = 1ull << 1;
constexpr cl_mem_flags CL_MEM_READ_ONLY = 1ull << 2;
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = 1ull << 5;

// ---- 程序与内核查询项 ----
constexpr cl_program_build_info CL_PROGRAM_BUILD_LOG = 0x1183;
constexpr cl_kernel_work_group_info CL_KERNEL_WORK_GROUP_SIZE = 0x11B0;
constexpr cl_bool CL_TRUE = 1;
constexpr cl_bool CL_FALSE = 0;

using cl_context_callback = void (CL_API_CALL*)(const char*, const void*, std::size_t, void*);

// API 函数指针表，加载成功后所有调用都走这张表。
struct ClApi {
    void* module;  // 已加载的 OpenCL 动态库句柄，卸载时用。
    cl_int (CL_API_CALL* clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
    cl_int (CL_API_CALL* clGetPlatformInfo)(cl_platform_id, cl_platform_info, std::size_t, void*, std::size_t*);
    cl_int (CL_API_CALL* clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
    cl_int (CL_API_CALL* clGetDeviceInfo)(cl_device_id, cl_device_info, std::size_t, void*, std::size_t*);
    cl_context (CL_API_CALL* clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                              cl_context_callback, void*, cl_int*);
    cl_command_queue (CL_API_CALL* clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
    cl_program (CL_API_CALL* clCreateProgramWithSource)(cl_context, cl_uint, const char**, const std::size_t*, cl_int*);
    cl_int (CL_API_CALL* clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
    cl_int (CL_API_CALL* clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, std::size_t, void*, std::size_t*);
    cl_kernel (CL_API_CALL* clCreateKernel)(cl_program, const char*, cl_int*);
    cl_int (CL_API_CALL* clSetKernelArg)(cl_kernel, cl_uint, std::size_t, const void*);
    cl_mem (CL_API_CALL* clCreateBuffer)(cl_context, cl_mem_flags, std::size_t, void*, cl_int*);
    cl_int (CL_API_CALL* clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t,
                                               const void*, cl_uint, const cl_event*, cl_event*);
    cl_int (CL_API_CALL* clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t,
                                              void*, cl_uint, const cl_event*, cl_event*);
    cl_int (CL_API_CALL* clEnqueueCopyBuffer)(cl_command_queue, cl_mem, cl_mem, std::size_t, std::size_t,
                                              std::size_t, cl_uint, const cl_event*, cl_event*);
    cl_int (CL_API_CALL* clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const std::size_t*,
                                                 const std::size_t*, const std::size_t*, cl_uint, const cl_event*, cl_event*);
    cl_int (CL_API_CALL* clFinish)(cl_command_queue);
    cl_int (CL_API_CALL* clReleaseKernel)(cl_kernel);
    cl_int (CL_API_CALL* clReleaseProgram)(cl_program);
    cl_int (CL_API_CALL* clReleaseMemObject)(cl_mem);
    cl_int (CL_API_CALL* clReleaseCommandQueue)(cl_command_queue);
    cl_int (CL_API_CALL* clReleaseContext)(cl_context);
    cl_int (CL_API_CALL* clGetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_kernel_work_group_info,
                                                   std::size_t, void*, std::size_t*);
};

// 全局唯一的 API 表，cl_load_library 成功后即可直接调用。
extern ClApi g_cl;

// 加载 OpenCL 动态库并解析函数地址。参数 preferred 可以为空，为空时按默认顺序尝试。
// 返回 true 表示加载成功且至少能枚举到一个平台。
bool cl_load_library(const char* preferred = nullptr);

// 把 OpenCL 错误码翻译成可读文字，便于日志定位。
const char* cl_error_text(cl_int err);

// 检查返回值，非 CL_SUCCESS 时打印上下文并退出，避免错误一路传播到深层逻辑。
void cl_check(cl_int err, const char* what);
