#include <cuda_runtime.h>
#include <cfloat>

const int THREADS_PER_BLOCK = 256;
const int MAX_N = 500000;

__device__ float g_partial[(MAX_N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK];
__device__ unsigned int g_done_blocks = 0;
__device__ float g_max, g_sum;

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__global__ void softmax_kernel(const float* input, float* output, int N) {
    auto max = g_max;
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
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
            g_partial[blockIdx.x] = my_sum;
            __threadfence();
            is_last_block = (atomicAdd(&g_done_blocks, 1) == gridDim.x - 1);
        }
    }

    __syncthreads();
    if (is_last_block) {
        float my_sum = 0.0f;
        int i;
        #pragma unroll
        for (i = 0; i < (gridDim.x + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; ++i) {
	    if (threadIdx.x + i * THREADS_PER_BLOCK < gridDim.x) {
                my_sum += g_partial[threadIdx.x + i * THREADS_PER_BLOCK];
	    }
        }
        tile_sum[warp_id] = warp_reduce_sum(my_sum);
        __syncthreads();
        if (warp_id == 0) {
            my_sum = (lane_id < THREADS_PER_BLOCK / 32 ? tile_sum[lane_id] : 0.0f);
            g_sum = warp_reduce_sum(my_sum);
            g_done_blocks = 0;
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

__global__ void reduce_max_kernel(const float* input, float* output, int N) {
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
            g_partial[blockIdx.x] = my_max;
            __threadfence();
            is_last_block = (atomicAdd(&g_done_blocks, 1) == gridDim.x - 1);
        }
    }

    __syncthreads();
    if (is_last_block) {
        float my_max = -FLT_MAX;
        int i;
        #pragma unroll
        for (i = 0; i < (gridDim.x + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; ++i) {
	    if (threadIdx.x + i * THREADS_PER_BLOCK < gridDim.x) {
                my_max = fmaxf(my_max, g_partial[threadIdx.x + i * THREADS_PER_BLOCK]);
	    }
        }
        tile_max[warp_id] = warp_reduce_max(my_max);
        __syncthreads();
        if (warp_id == 0) {
            my_max = (lane_id < THREADS_PER_BLOCK / 32 ? tile_max[lane_id] : -FLT_MAX);
            g_max = warp_reduce_max(my_max);
            g_done_blocks = 0;
        }
    }
}

__global__ void divide_kernel(float* output, int N) {
    float gsum = g_sum;
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // output[idx] = __fdividef(output[idx], gsum);
        output[idx] /= gsum;
    }
}
// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = THREADS_PER_BLOCK;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    reduce_max_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    softmax_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    divide_kernel<<<blocksPerGrid, threadsPerBlock>>>(output, N);
    cudaDeviceSynchronize();
}
