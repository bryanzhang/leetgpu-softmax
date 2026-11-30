// Harness self-check only, not a GPU solution: copies the input to the host and computes the
// softmax there in double precision. It must pass every functional test; its timing is meaningless.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void solve(const float* input, float* output, int N) {
    std::vector<float> x(N);
    cudaMemcpy(x.data(), input, N * sizeof(float), cudaMemcpyDeviceToHost);
    double m = x[0];
    for (float v : x) m = std::max(m, static_cast<double>(v));
    double sum = 0.0;
    for (float v : x) sum += std::exp(v - m);
    std::vector<float> y(N);
    for (int i = 0; i < N; ++i) y[i] = static_cast<float>(std::exp(x[i] - m) / sum);
    cudaMemcpy(output, y.data(), N * sizeof(float), cudaMemcpyHostToDevice);
}
