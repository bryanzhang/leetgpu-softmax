#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cuda/atomic>

const int THREADS_PER_BLOCK = 256;
const int MAX_N = 500000;

using device_atomic = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>;

__device__ unsigned int g_done_blocks = 0, g_done_norm_blocks = 0;
__device__ float g_partial_maxes[(MAX_N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK];
__device__ float g_partial_sums[(MAX_N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK];
__device__ float g_sum, g_max;

// Maps a float to an int whose signed order matches the float order (NaN excluded): non-negative
// floats keep their bits; negative floats get their 31 low bits flipped, so a larger magnitude
// becomes a smaller int. The mapping is its own inverse.
__device__ __forceinline__ int float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return i ^ ((i >> 31) & 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int i) {
    return __int_as_float(i ^ ((i >> 31) & 0x7fffffff));
}

// __reduce_max_sync (sm_80+, a single REDUX instruction) only takes integers.
__inline__ __device__ float warp_reduce_max(float my_max) {
    return ordered_int_to_float(__reduce_max_sync(0xffffffff, float_to_ordered_int(my_max)));
}

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__inline__ __device__ void reduce_max_sum(const float* input, float* output, int N) {
    __shared__ float tile_maxes[THREADS_PER_BLOCK / 32], tile_sums[THREADS_PER_BLOCK / 32];
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    auto warp_id = (threadIdx.x / 32);
    auto lane_id = (threadIdx.x % 32);
    auto my_input = (idx < N ? input[idx] : -FLT_MAX);
    auto my_max = warp_reduce_max(my_input);
    auto my_exp = (idx < N ? __expf(my_input - my_max) : 0.0f);
    auto my_sum = warp_reduce_sum(my_exp);
    tile_maxes[warp_id] = my_max;
    tile_sums[warp_id] = my_sum;
    __syncthreads();
    __shared__ bool is_last_block;
    if (warp_id == 0) [[unlikely]] {
        my_max = (lane_id < THREADS_PER_BLOCK / 32 ? tile_maxes[lane_id] : -FLT_MAX);
        my_sum = (lane_id < THREADS_PER_BLOCK / 32 ? tile_sums[lane_id] : 0.0f);
        auto new_max = warp_reduce_max(my_max);
        auto new_sum = warp_reduce_sum(my_sum * __expf(my_max - new_max));  // NOTE(junhaozhang): very easy to make it wrong! 
        if (lane_id == 0) {
            g_partial_sums[blockIdx.x] = new_sum;
            g_partial_maxes[blockIdx.x] = new_max;
            is_last_block = (device_atomic(g_done_blocks).fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x / 2 - 1);
        }
    }

    __syncthreads();
    if (is_last_block) [[unlikely]] {
        float my_max = -FLT_MAX;
        float my_sum = 0.0f;
	// NOTE(junhaozhang): 以下两个循环很容易写错!
        #pragma unroll
        for (int i = 0; i < (gridDim.x / 2 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; ++i) {
            auto pos = threadIdx.x + i * THREADS_PER_BLOCK;
            if (pos < gridDim.x / 2) {
                my_max = fmaxf(my_max, g_partial_maxes[pos]);
            }
        }
        #pragma unroll
	for (int i = 0; i < (gridDim.x / 2 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; ++i) {
	    auto pos = threadIdx.x + i * THREADS_PER_BLOCK;
	    if (pos < gridDim.x / 2) {
                my_sum += (g_partial_sums[pos] * __expf(g_partial_maxes[pos] - my_max));
	    }
	}
        auto new_max = warp_reduce_max(my_max);
        tile_maxes[warp_id] = new_max;
        auto new_sum = warp_reduce_sum(my_sum * __expf(my_max - new_max));
        tile_sums[warp_id] = new_sum;
        __syncthreads();
        if (warp_id == 0) [[unlikely]] {
            my_max = (lane_id < THREADS_PER_BLOCK / 32 ? tile_maxes[lane_id] : -FLT_MAX);
            my_sum = (lane_id < THREADS_PER_BLOCK / 32 ? tile_sums[lane_id] : 0.0f);
            new_max = warp_reduce_max(my_max);
            new_sum = warp_reduce_sum(my_sum * __expf(my_max - new_max));
            if (lane_id == 0) {
                g_max = new_max;
                g_sum = new_sum;
                device_atomic(g_done_blocks).store((unsigned int)-1, cuda::memory_order_release);
            }
        }
    }
}

__global__ void softmax_kernel(const float* input, float* output, int N) {
    if (blockIdx.x < gridDim.x / 2) {
        reduce_max_sum(input, output, N);
    } else {  // normalize with max and sum.
        if (threadIdx.x == 0) {
            while (device_atomic(g_done_blocks).load(cuda::memory_order_acquire) != (unsigned int)-1) {
                __nanosleep(100);
            }
        }
        auto idx = (blockIdx.x - gridDim.x / 2) * blockDim.x + threadIdx.x;
        __syncthreads();
        if (idx < N) {
            output[idx] = __expf(input[idx] - g_max) / g_sum;
        }
	__shared__ bool is_last_block;
	if (threadIdx.x == 0) {
	    is_last_block = (atomicAdd(&g_done_norm_blocks, 1) == gridDim.x / 2 - 1);
	}
	__syncthreads();
	if (is_last_block) {
            g_done_blocks = 0;
            g_done_norm_blocks = 0;
	}
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = THREADS_PER_BLOCK;
    int blocksPerGrid = 2 * ((N + threadsPerBlock - 1) / threadsPerBlock);

    softmax_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    // cudaDeviceSynchronize();
}
