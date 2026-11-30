#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                \
                         __FILE__, __LINE__, cudaGetErrorString(err));       \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

namespace {

__device__ inline float to_float(float x) { return x; }
__device__ inline float to_float(__half x) { return __half2float(x); }
__device__ inline float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ inline void from_float(T* dst, float val);

template <>
__device__ inline void from_float<float>(float* dst, float val) {
    *dst = val;
}

template <>
__device__ inline void from_float<__half>(__half* dst, float val) {
    *dst = __float2half(val);
}

template <>
__device__ inline void from_float<__nv_bfloat16>(__nv_bfloat16* dst, float val) {
    *dst = __float2bfloat16(val);
}

// Baseline educational kernel:
// - Grid: (ceil(N / Br), B * H)
// - Block: Br threads (1 thread per local query row `tid` in [0, Br))
// - Stages K and V tiles in shared memory, keeps Q and accumulator `acc` in registers.
template <typename scalar_t, int Br, int Bc, int MaxD>
__global__ void flash_attention_fwd_kernel(
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    scalar_t* __restrict__ o_ptr,
    int B, int H, int N, int D,
    long long stride_qb, long long stride_qh, long long stride_qn, long long stride_qd,
    long long stride_kb, long long stride_kh, long long stride_kn, long long stride_kd,
    long long stride_vb, long long stride_vh, long long stride_vn, long long stride_vd,
    long long stride_ob, long long stride_oh, long long stride_on, long long stride_od,
    float sm_scale,
    bool causal
) {
    int q_block = blockIdx.x;
    int bh = blockIdx.y;
    int batch_id = bh / H;
    int head_id = bh % H;

    int tid = threadIdx.x;
    int q_row = q_block * Br + tid;
    bool q_valid = (tid < Br) && (q_row < N);

    const scalar_t* q_base = q_ptr + batch_id * stride_qb + head_id * stride_qh;
    const scalar_t* k_base = k_ptr + batch_id * stride_kb + head_id * stride_kh;
    const scalar_t* v_base = v_ptr + batch_id * stride_vb + head_id * stride_vh;
    scalar_t* o_base       = o_ptr + batch_id * stride_ob + head_id * stride_oh;

    __shared__ float smem_K[Bc][MaxD];
    __shared__ float smem_V[Bc][MaxD];

    float q_reg[MaxD];
    float acc[MaxD];
    #pragma unroll
    for (int d = 0; d < MaxD; ++d) {
        q_reg[d] = 0.0f;
        acc[d] = 0.0f;
    }

    if (q_valid) {
        for (int d = 0; d < D; ++d) {
            q_reg[d] = to_float(q_base[q_row * stride_qn + d * stride_qd]);
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int start_n = 0; start_n < N; start_n += Bc) {
        if (causal && (start_n > q_block * Br + Br - 1)) {
            break;
        }

        for (int idx = tid; idx < Bc * D; idx += blockDim.x) {
            int r = idx / D;
            int c = idx % D;
            int k_row = start_n + r;
            if (r < Bc && k_row < N && c < D) {
                smem_K[r][c] = to_float(k_base[k_row * stride_kn + c * stride_kd]);
                smem_V[r][c] = to_float(v_base[k_row * stride_vn + c * stride_vd]);
            } else if (r < Bc && c < MaxD) {
                smem_K[r][c] = 0.0f;
                smem_V[r][c] = 0.0f;
            }
        }
        __syncthreads();

        if (q_valid) {
            float scores[Bc];
            float block_max = -INFINITY;

            for (int j = 0; j < Bc; ++j) {
                int k_idx = start_n + j;
                bool valid = (k_idx < N) && (!causal || (k_idx <= q_row));
                if (!valid) {
                    scores[j] = -INFINITY;
                } else {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += q_reg[d] * smem_K[j][d];
                    }
                    float s = dot * sm_scale;
                    scores[j] = s;
                    block_max = fmaxf(block_max, s);
                }
            }

            float safe_m_i = q_valid ? m_i : 0.0f;
            float new_m = fmaxf(safe_m_i, block_max);
            float alpha = q_valid ? expf(safe_m_i - new_m) : 1.0f;

            float p[Bc];
            float row_sum = 0.0f;
            for (int j = 0; j < Bc; ++j) {
                int k_idx = start_n + j;
                bool valid = (k_idx < N) && (!causal || (k_idx <= q_row));
                if (valid) {
                    float pj = expf(scores[j] - new_m);
                    p[j] = pj;
                    row_sum += pj;
                } else {
                    p[j] = 0.0f;
                }
            }

            float l_new = alpha * l_i + row_sum;

            for (int d = 0; d < D; ++d) {
                float pv_d = 0.0f;
                for (int j = 0; j < Bc; ++j) {
                    pv_d += p[j] * smem_V[j][d];
                }
                acc[d] = alpha * acc[d] + pv_d;
            }

            m_i = new_m;
            l_i = l_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        float safe_l = (l_i > 0.0f) ? l_i : 1.0f;
        for (int d = 0; d < D; ++d) {
            float out_val = acc[d] / safe_l;
            from_float(o_base + q_row * stride_on + d * stride_od, out_val);
        }
    }
}

// Simple CPU reference in FP32 for correctness checks
void flash_attention_cpu_ref(
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    std::vector<float>& O,
    int B, int H, int N, int D,
    float sm_scale,
    bool causal
) {
    auto idx4 = [&](int b, int h, int n, int d) {
        return ((b * H + h) * N + n) * D + d;
    };

    std::vector<float> scores(N);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < N; ++i) {
                float row_max = -INFINITY;
                for (int j = 0; j < N; ++j) {
                    if (causal && j > i) {
                        scores[j] = -INFINITY;
                        continue;
                    }
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += Q[idx4(b, h, i, d)] * K[idx4(b, h, j, d)];
                    }
                    float s = dot * sm_scale;
                    scores[j] = s;
                    if (s > row_max) row_max = s;
                }

                float sum_exp = 0.0f;
                for (int j = 0; j < N; ++j) {
                    scores[j] = std::isfinite(scores[j]) ? std::exp(scores[j] - row_max) : 0.0f;
                    sum_exp += scores[j];
                }

                float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int j = 0; j < N; ++j) {
                        acc += scores[j] * V[idx4(b, h, j, d)];
                    }
                    O[idx4(b, h, i, d)] = acc * inv_sum;
                }
            }
        }
    }
}

} // namespace

int main() {
    constexpr int B = 2;
    constexpr int H = 4;
    constexpr int N = 130; // intentionally non-multiple of 64 to test boundary masking
    constexpr int D = 64;
    constexpr bool kCausal = true;

    constexpr int Br = 64;
    constexpr int Bc = 64;
    constexpr int MaxD = 128;

    const size_t numel = static_cast<size_t>(B) * H * N * D;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<float> h_Q(numel), h_K(numel), h_V(numel), h_O_ref(numel, 0.0f), h_O_gpu(numel, 0.0f);
    std::srand(42);
    for (size_t i = 0; i < numel; ++i) {
        h_Q[i] = (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 2.0f;
        h_K[i] = (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 2.0f;
        h_V[i] = (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 2.0f;
    }

    flash_attention_cpu_ref(h_Q, h_K, h_V, h_O_ref, B, H, N, D, sm_scale, kCausal);

    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, numel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, numel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V, numel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O, numel * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), numel * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), numel * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), numel * sizeof(float), cudaMemcpyHostToDevice));

    long long stride_d = 1;
    long long stride_n = D;
    long long stride_h = static_cast<long long>(N) * D;
    long long stride_b = static_cast<long long>(H) * N * D;

    dim3 grid((N + Br - 1) / Br, B * H);
    dim3 block(Br);

    // Warmup
    flash_attention_fwd_kernel<float, Br, Bc, MaxD><<<grid, block>>>(
        d_Q, d_K, d_V, d_O,
        B, H, N, D,
        stride_b, stride_h, stride_n, stride_d,
        stride_b, stride_h, stride_n, stride_d,
        stride_b, stride_h, stride_n, stride_d,
        stride_b, stride_h, stride_n, stride_d,
        sm_scale, kCausal
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    flash_attention_fwd_kernel<float, Br, Bc, MaxD><<<grid, block>>>(
        d_Q, d_K, d_V, d_O,
        B, H, N, D,
        stride_b, stride_h, stride_n, stride_d,
        stride_b, stride_h, stride_n, stride_d,
        stride_b, stride_h, stride_n, stride_d,
        stride_b, stride_h, stride_n, stride_d,
        sm_scale, kCausal
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_O_gpu.data(), d_O, numel * sizeof(float), cudaMemcpyDeviceToHost));

    double max_abs_err = 0.0;
    for (size_t i = 0; i < numel; ++i) {
        double err = std::abs(static_cast<double>(h_O_gpu[i]) - static_cast<double>(h_O_ref[i]));
        if (err > max_abs_err) max_abs_err = err;
    }

    std::printf("max_abs_err: %.6e | kernel time: %.4f ms\n", max_abs_err, elapsed_ms);

    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_O));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 0;
}