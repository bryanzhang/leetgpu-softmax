#include <cuda_runtime.h>
#include <cfloat>

const int THREADS_PER_BLOCK = 256;
const int MAX_N = 500000;

__device__ float g_partial_sums[(MAX_N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK];
__device__ float g_partial_maxes[(MAX_N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK];
__device__ unsigned int g_done_max_blocks = 0, g_done_sum_blocks = 0, g_done_norm_blocks = 0;
__device__ float g_max, g_sum;

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__inline__ __device__ void reduce_exp_sum(const float* input, float* output, int N) {
    // NOTE(junhaozhang): use volatile, and only use thread 0 spin, nanosleep to reduce resource occupation too much.
    if (threadIdx.x == 0) {
        while (*(volatile unsigned int*)&g_done_max_blocks != (unsigned int)-1) {
	    __nanosleep(100);
       	}
    }
    __syncthreads();

    auto max = g_max;
    auto idx = (blockIdx.x - gridDim.x / 3) * blockDim.x + threadIdx.x;
    // float my_value = (idx < N ? __expf(input[idx] - max): 0.0f);
    float my_value = (idx < N ? expf(input[idx] - max): 0.0f);
    auto warp_id = (threadIdx.x / 32);
    auto lane_id = (threadIdx.x % 32);
    __shared__ float tile_sum[THREADS_PER_BLOCK / 32];
    if (idx < N) {
        output[idx] = my_value;
    }
    tile_sum[warp_id] = warp_reduce_sum(my_value);
    __syncthreads();
    __shared__ bool is_last_block;
    if (warp_id == 0) {
        float my_sum = (lane_id < THREADS_PER_BLOCK / 32 ? tile_sum[lane_id] : 0.0f);
        my_sum = warp_reduce_sum(my_sum);  // sum in the block.
        if (lane_id == 0) {
            g_partial_sums[blockIdx.x - gridDim.x / 3] = my_sum;
            __threadfence();
            is_last_block = (atomicAdd(&g_done_sum_blocks, 1) == gridDim.x / 3 - 1);
        }
    }

    __syncthreads();
    if (is_last_block) {
        float my_sum = 0.0f;
        int i;
        #pragma unroll
        for (i = 0; i < (gridDim.x / 3 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; ++i) {
	    if (threadIdx.x + i * THREADS_PER_BLOCK < gridDim.x / 3) {
                my_sum += g_partial_sums[threadIdx.x + i * THREADS_PER_BLOCK];
	    }
        }
        tile_sum[warp_id] = warp_reduce_sum(my_sum);
        __syncthreads();
        if (warp_id == 0) {
            my_sum = (lane_id < THREADS_PER_BLOCK / 32 ? tile_sum[lane_id] : 0.0f);
            g_sum = warp_reduce_sum(my_sum);
	    if (lane_id == 0) {
                atomicExch(&g_done_sum_blocks, (unsigned int)-1);
	    }
        }
    }
}

__inline__ __device__ float warp_reduce_max(float my_max) {
    // TODO(junhaozhang): use __reduce_max_sync instead,but need to flip the bits first.
    float other = __shfl_xor_sync(0xffffffff, my_max, 16);
    my_max = fmaxf(my_max, other);
    other = __shfl_xor_sync(0xffffffff, my_max, 8);
    my_max = fmaxf(my_max, other);
    other = __shfl_xor_sync(0xffffffff, my_max, 4);
    my_max = fmaxf(my_max, other);
    other = __shfl_xor_sync(0xffffffff, my_max, 2);
    my_max = fmaxf(my_max, other);
    other = __shfl_xor_sync(0xffffffff, my_max, 1);
    my_max = fmaxf(my_max, other);
    return my_max;
}

__inline__ __device__ void reduce_max(const float* input, float* output, int N) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    float my_max = (idx < N ? input[idx] : -FLT_MAX);
    auto warp_id = (threadIdx.x / 32);
    auto lane_id = (threadIdx.x % 32);
    __shared__ float tile_max[THREADS_PER_BLOCK / 32];
    tile_max[warp_id] = warp_reduce_max(my_max);
    __syncthreads();
    __shared__ bool is_last_block;
    if (warp_id == 0) {
        my_max = (lane_id < THREADS_PER_BLOCK / 32 ? tile_max[lane_id] : -FLT_MAX);
        my_max = warp_reduce_max(my_max);  // max in the block.
        if (lane_id == 0) {
            g_partial_maxes[blockIdx.x] = my_max;
            __threadfence();
            is_last_block = (atomicAdd(&g_done_max_blocks, 1) == gridDim.x / 3 - 1);
        }
    }

    __syncthreads();
    if (is_last_block) {
        float my_max = -FLT_MAX;
        int i;
        #pragma unroll
        for (i = 0; i < (gridDim.x / 3 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; ++i) {
	    if (threadIdx.x + i * THREADS_PER_BLOCK < gridDim.x / 3) {
                my_max = fmaxf(my_max, g_partial_maxes[threadIdx.x + i * THREADS_PER_BLOCK]);
	    }
        }
        tile_max[warp_id] = warp_reduce_max(my_max);
        __syncthreads();
        if (warp_id == 0) {
            my_max = (lane_id < THREADS_PER_BLOCK / 32 ? tile_max[lane_id] : -FLT_MAX);
            g_max = warp_reduce_max(my_max);
	    if (lane_id == 0) {
                atomicExch(&g_done_max_blocks, (unsigned int)-1);
	    }
        }
    }
}

__inline__ __device__ void normalize(float* output, int N) {
    if (threadIdx.x == 0) {
        while (*(volatile unsigned int*)&g_done_max_blocks != (unsigned int)-1 || *(volatile unsigned int*)&g_done_sum_blocks != (unsigned int)-1) {
	    __nanosleep(100);
       	}
    }
    __syncthreads();

    float gsum = g_sum;
    auto idx = (blockIdx.x - 2 * gridDim.x / 3) * blockDim.x + threadIdx.x;
    __shared__ bool is_last;
    if (idx < N) {
        // output[idx] = __fdividef(output[idx], gsum);
        output[idx] /= gsum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        is_last = (atomicAdd(&g_done_norm_blocks, 1) == gridDim.x / 3 - 1);
    }

    if (threadIdx.x == 0 && is_last) {
        g_done_max_blocks = 0;
	g_done_sum_blocks = 0;
	g_done_norm_blocks = 0;
    }
}

__global__ void fused_softmax_kernel(const float* input, float* output, int N) {
    if (blockIdx.x < gridDim.x / 3) {
        reduce_max(input, output, N);
    } else if (blockIdx.x < 2 * gridDim.x / 3) {
	reduce_exp_sum(input, output, N);
    } else {
	normalize(output, N);
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = THREADS_PER_BLOCK;
    int blocksPerGrid = 3 * ((N + threadsPerBlock - 1) / threadsPerBlock);

    fused_softmax_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}
