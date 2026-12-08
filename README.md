# leetgpu-softmax

> **Deprecated:** this repository has moved to [bryanzhang/leetgpu-cuda](https://github.com/bryanzhang/leetgpu-cuda/tree/main/softmax), directory `softmax/`, with its full history. It is archived and no longer updated.

A local stand-in for the LeetGPU [Softmax](https://leetgpu.com/challenges/softmax) judge,
for iterating without using the daily submission limit.

```bash
./run.sh solutions/v1.cu      # like "Run": compile + the example test
./submit.sh solutions/v1.cu   # like "Submit": 10 functional tests, the performance test, occupancy, resource usage
./debug.sh solutions/v1.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/5_softmax/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* input, float* output, int N)`.
- Reference `exp(input - max) / sum(exp(input - max))`. Every element must pass
  `|got - ref| <= 1e-5 + 1e-5 * |ref|` (`torch.allclose`).
- The 10 functional tests: `[1,2,3]`, 4 zeros, `[-1,-2,-3]`, `[1,-2,3,-4]`, `[1e-6 .. 1e-9]`,
  `[10,15,20]`, a single element, 10 equal values, 2,048 values in U(0, 10), `[1000,1,2,3]`.
- Performance test: N = 500,000 in U(-10, 10). It has been 500,000 in every version of the
  challenge definition (unlike Dot Product, whose performance test used N = 5 until 2026-10-12).
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: A100 PCIe 40GB (1,555 GB/s) instead of LeetGPU's A100 80GB (1,935-2,039 GB/s).
  The performance test only moves 4 MB (2 MB in, 2 MB out), about 2 µs at peak bandwidth,
  so its time is mostly kernel launches and the synchronization needed for the global max and
  sum; the memory difference should matter little.
- **Reference**: torch computes it in FP32 on the GPU; here it is computed in double on the CPU
  and rounded to float. They differ by about 1e-7 relative, far below the tolerance.
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ
  but the sizes and distributions are the same.
- **Output**: LeetGPU allocates it with `torch.empty(N)`. Here it is set to NaN before every
  call, so an element that is never written always fails.
- **Out-of-bounds guards**: `input` is followed by 1 MB of `1e30f`, so reading past N corrupts
  the max (and the sum) and the output becomes zeros or NaN. (A NaN guard would not work:
  `fmaxf()` ignores NaN.) On LeetGPU the memory after a tensor usually holds other tensors, so
  such reads give wrong answers there even if they are harmless on a fresh machine. `output`
  is followed by 255 sentinel floats that are checked after every call, so writing past
  `output[N - 1]` fails too. `debug.sh` turns the guards off (`HARNESS_GUARDS=0`) so that
  compute-sanitizer sees the real buffer bounds.
- **Timing**: LeetGPU's exact method is not public. Each call to `solve()` is timed with CUDA
  events on the default stream (5 warmup calls, median of 20), twice:
  - *L2 warm*: repeated calls; the data stays in the 40 MB L2.
  - *L2 cold*: L2 is flushed before every call, so the input comes from DRAM.
- **Shared Mem** in the resource table is static shared memory from ptxas; dynamic shared
  memory requested at launch is not included.
- **Occupancy** (not shown by LeetGPU): after the timing runs, `solve()` is called 5 more times
  with CUPTI launch tracing (what nsys uses). For each kernel it launches, the report shows the
  grid, block and dynamic shared memory, the theoretical occupancy from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and which resource limits it, the number of
  waves, and the kernel's GPU time (L2 warm). Achieved occupancy needs Nsight Compute performance
  counters, which rented containers usually do not allow (`ERR_NVGPUCTRPERM`). The report is
  skipped under compute-sanitizer, which does not allow a second CUPTI subscriber.

## Precision note

At N = 500,000 the sum of `exp(x - max)` is about 25,000, so every output is below about 4e-5
and `atol = 1e-5` is a quarter of the largest value: the performance test checks precision only
loosely. The functional tests, whose outputs are around 0.1 to 1, are where precision matters.

## Self-check

```bash
./submit.sh solutions/starter.cu       # official empty starter: must fail
./submit.sh solutions/sanity_host.cu   # computes on the CPU: must pass (timing meaningless)
```
