#pragma once
// 科学计算内核集合：全部写在同一个源码字符串里，启动时一次性编译成程序对象。
// 好处是工具只有一个可执行文件，不依赖外部的 .cl 文件，拷到别的机器也能直接跑。

// 内核统一用单精度浮点，AMD 核显的 FP32 吞吐远高于 FP64，科学计算里做预处理够用。
// 大数组都做了边界判断，global size 向上取整多出来的线程不会越界写内存。
inline const char* V_KERNEL_SOURCE = R"CLC(
// y = a * x + y，线性代数里最基础的一步，常用来测访存带宽。
__kernel void saxpy(__global const float* x, __global float* y, const float a, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

// c = a + b，纯向量加法，和 saxpy 一起构成向量运算的基本盘。
__kernel void vec_add(__global const float* a, __global const float* b, __global float* c, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// 分块矩阵乘法 C = A * B：16x16 的工作组各自负责一个 16x16 的输出块，
// 每轮把 16 个元素搬进局部内存复用，实测这套配置在核显上比寄存器分块版本快得多。
__kernel void gemm(__global const float* A, __global const float* B, __global float* C, const unsigned int n) {
    const unsigned int tx = get_local_id(0);
    const unsigned int ty = get_local_id(1);
    const unsigned int row = get_group_id(1) * 16 + ty;
    const unsigned int col = get_group_id(0) * 16 + tx;
    __local float local_a[16][16];
    __local float local_b[16][16];
    float acc = 0.0f;
    const unsigned int tiles = (n + 15) / 16;
    for (unsigned int t = 0; t < tiles; ++t) {
        const unsigned int a_col = t * 16 + tx;
        const unsigned int b_row = t * 16 + ty;
        local_a[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0f;
        local_b[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (unsigned int k = 0; k < 16; ++k) {
            acc += local_a[ty][k] * local_b[k][tx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < n && col < n) {
        C[row * n + col] = acc;
    }
}

// 第一级归约：每个工作组用步长遍历输入，把块内和写进 partial 数组。
__kernel void reduce_partial(__global const float* input, __global float* partial, const unsigned int n) {
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = get_global_id(0); i < n; i += get_global_size(0)) {
        sum += input[i];
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    // 树形归约，每轮把区间减半，log2(256)=8 轮就能把整块加起来。
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        partial[get_group_id(0)] = scratch[0];
    }
}

// 第二级归约：用一个工作组把各块的 partial 再加一遍，得到最终标量。
__kernel void reduce_final(__global const float* partial, __global float* output, const unsigned int count) {
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = lid; i < count; i += group_size) {
        sum += partial[i];
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        output[0] = scratch[0];
    }
}

// 点积的第一级：先做逐元素相乘再块内求和，结构和求和归约完全一样。
__kernel void dot_partial(__global const float* a, __global const float* b, __global float* partial, const unsigned int n) {
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = get_global_id(0); i < n; i += get_global_size(0)) {
        sum += a[i] * b[i];
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        partial[get_group_id(0)] = scratch[0];
    }
}

// 逐元素超越函数：y = sin(x) * exp(-|x|) + sqrt(|x|)，用来看特殊函数单元的表现。
__kernel void math_map(__global const float* x, __global float* y, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float v = x[i];
        const float av = fabs(v);
        y[i] = sin(v) * exp(-av) + sqrt(av);
    }
}

// 蒙特卡洛估算圆周率：每个线程用 32 位 xorshift 产生点，落在圆内的计数后块内归约。
// 核显上 64 位整数乘法比较贵，用 32 位状态能把采样速度提上去，精度对蒙特卡洛足够。
__kernel void monte_carlo_pi(__global unsigned int* hits, const unsigned int seed, const unsigned int samples_per_item) {
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local unsigned int scratch[256];
    // 每个线程从不同种子出发，避免线程之间生成相同序列。
    unsigned int state = seed ^ (get_global_id(0) * 747796405u) ^ 0x9E3779B9u;
    if (state == 0u) {
        state = 0x6C078965u;
    }
    unsigned int count = 0;
    for (unsigned int s = 0; s < samples_per_item; ++s) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float px = (float)(state & 0xFFFFFFu) * (1.0f / 16777216.0f);
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float py = (float)(state & 0xFFFFFFu) * (1.0f / 16777216.0f);
        count += (px * px + py * py <= 1.0f) ? 1u : 0u;
    }
    scratch[lid] = count;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // 每个工作组只对全局计数器做一次原子加，竞争很小。
    if (lid == 0) {
        atomic_add(hits, scratch[0]);
    }
}

// 二维热传导的一步显式差分：五点格式，边界保持原值，其余点按拉普拉斯算子更新。
__kernel void heat_step(__global const float* src, __global float* dst, const unsigned int nx, const unsigned int ny, const float alpha) {
    const unsigned int x = get_global_id(0);
    const unsigned int y = get_global_id(1);
    if (x >= nx || y >= ny) {
        return;
    }
    if (x == 0 || y == 0 || x == nx - 1 || y == ny - 1) {
        dst[y * nx + x] = src[y * nx + x];
        return;
    }
    const float center = src[y * nx + x];
    const float left = src[y * nx + x - 1];
    const float right = src[y * nx + x + 1];
    const float up = src[(y - 1) * nx + x];
    const float down = src[(y + 1) * nx + x];
    dst[y * nx + x] = center + alpha * (left + right + up + down - 4.0f * center);
}

// 把计数器清零。用内核清零比主机端写回更快，也不会让命令队列停下来等主机。
__kernel void zero_uint(__global unsigned int* target) {
    target[0] = 0u;
}

// 向量化版本的 saxpy：一个工作项处理四个元素，访存指令减少到四分之一。
__kernel void saxpy4(__global const float4* x, __global float4* y, const float a, const unsigned int n4) {
    const unsigned int i = get_global_id(0);
    if (i < n4) {
        y[i] = a * x[i] + y[i];
    }
}

// 向量化版本的向量加法。
__kernel void vec_add4(__global const float4* a, __global const float4* b, __global float4* c, const unsigned int n4) {
    const unsigned int i = get_global_id(0);
    if (i < n4) {
        c[i] = a[i] + b[i];
    }
}

// 向量化版本的超越函数，四个分量分别计算后再打包写回。
__kernel void math_map4(__global const float4* x, __global float4* y, const unsigned int n4) {
    const unsigned int i = get_global_id(0);
    if (i < n4) {
        const float4 v = x[i];
        const float4 av = fabs(v);
        float4 out;
        out.x = sin(v.x) * exp(-av.x) + sqrt(av.x);
        out.y = sin(v.y) * exp(-av.y) + sqrt(av.y);
        out.z = sin(v.z) * exp(-av.z) + sqrt(av.z);
        out.w = sin(v.w) * exp(-av.w) + sqrt(av.w);
        y[i] = out;
    }
}

// 向量化版本的第一级归约，一个工作项一次读四个元素。
__kernel void reduce_partial4(__global const float4* input, __global float* partial, const unsigned int n4) {
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = get_global_id(0); i < n4; i += get_global_size(0)) {
        const float4 v = input[i];
        sum += v.x + v.y + v.z + v.w;
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        partial[get_group_id(0)] = scratch[0];
    }
}

// 向量化版本的点积第一级，逐分量相乘后累加。
__kernel void dot_partial4(__global const float4* a, __global const float4* b, __global float* partial, const unsigned int n4) {
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = get_global_id(0); i < n4; i += get_global_size(0)) {
        const float4 va = a[i];
        const float4 vb = b[i];
        sum += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        partial[get_group_id(0)] = scratch[0];
    }
}
)CLC";
