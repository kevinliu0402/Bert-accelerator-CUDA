// CUTLASS GEMMs for the BERT FFN/QKV shapes, with bias and activation fused into the
// epilogue, compared with cuBLAS at the same precision.
//
//   FP16 tensor cores (Turing HMMA 16x8x8), FP32 accumulate, two threadblock tiles
//   FP32 SIMT (CUDA cores), the same math as the hand-written reg64 kernel
//
// Bias is fused by passing it as the C operand with leading dimension 0, so every row of
// C reads the same bias vector: D = act(1.0 * A*W + 1.0 * bias).
//
//   cutlass_gemm [--iters N] [--csv FILE]
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_generic.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/version.h"

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)
#define CB(x)                                                                                   \
    do {                                                                                        \
        cublasStatus_t s_ = (x);                                                                \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                      \
            std::fprintf(stderr, "%s:%d cuBLAS error %d\n", __FILE__, __LINE__, (int)s_);       \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

using RowMajor = cutlass::layout::RowMajor;
using cutlass::half_t;
namespace thr = cutlass::epilogue::thread;

enum Act { kNone = 0, kGelu = 1 };

// ------------------------------------------------------------------ kernel definitions
template <template <typename> class Fn, typename Out, int Count>
using Epi = thr::LinearCombinationGeneric<Fn, Out, Count, float, float>;

// FP16 tensor-core GEMM, Turing (sm_75): mma.sync m16n8k8.
template <template <typename> class Fn, int TM, int TN, int WM, int WN>
using GemmF16 = cutlass::gemm::device::Gemm<
    half_t, RowMajor, half_t, RowMajor, half_t, RowMajor, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75, cutlass::gemm::GemmShape<TM, TN, 32>, cutlass::gemm::GemmShape<WM, WN, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>, Epi<Fn, half_t, 8>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;

// FP32 SIMT GEMM on CUDA cores.
template <template <typename> class Fn>
using GemmF32 = cutlass::gemm::device::Gemm<
    float, RowMajor, float, RowMajor, float, RowMajor, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm50,
    cutlass::gemm::GemmShape<64, 64, 8>, cutlass::gemm::GemmShape<32, 32, 8>, cutlass::gemm::GemmShape<1, 1, 1>,
    Epi<Fn, float, 1>, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;

template <typename Gemm, typename T>
void run_gemm(const T* A, const T* W, const T* bias, T* D, int M, int N, int K, cudaStream_t s) {
    typename Gemm::Arguments args({M, N, K}, {A, K}, {W, N}, {bias, 0}, {D, N}, {1.0f, 1.0f});
    Gemm op;
    cutlass::Status st = op.can_implement(args);
    if (st != cutlass::Status::kSuccess) {
        std::fprintf(stderr, "can_implement: %s (M=%d N=%d K=%d)\n", cutlassGetStatusString(st), M, N, K);
        std::exit(1);
    }
    st = op(args, nullptr, s);
    if (st != cutlass::Status::kSuccess) {
        std::fprintf(stderr, "run: %s\n", cutlassGetStatusString(st));
        std::exit(1);
    }
}

struct Impl {
    const char* name;
    bool fp16;
    int tile_m, tile_n;
    void (*f16)(const half_t*, const half_t*, const half_t*, half_t*, int, int, int, Act, cudaStream_t);
    void (*f32)(const float*, const float*, const float*, float*, int, int, int, Act, cudaStream_t);
};

template <int TM, int TN, int WM, int WN>
void f16_impl(const half_t* A, const half_t* W, const half_t* b, half_t* D, int M, int N, int K, Act act,
              cudaStream_t s) {
    if (act == kGelu) run_gemm<GemmF16<thr::GELU_taylor, TM, TN, WM, WN>>(A, W, b, D, M, N, K, s);
    else run_gemm<GemmF16<thr::Identity, TM, TN, WM, WN>>(A, W, b, D, M, N, K, s);
}

void f32_impl(const float* A, const float* W, const float* b, float* D, int M, int N, int K, Act act, cudaStream_t s) {
    if (act == kGelu) run_gemm<GemmF32<thr::GELU_taylor>>(A, W, b, D, M, N, K, s);
    else run_gemm<GemmF32<thr::Identity>>(A, W, b, D, M, N, K, s);
}

// ------------------------------------------------------------------ reference and timing
static float gelu_ref(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    template <typename F>
    float us(F f, int iters, cudaStream_t s) {
        for (int i = 0; i < 10; ++i) f();
        float best = 1e30f;
        for (int r = 0; r < 5; ++r) {
            CK(cudaEventRecord(a, s));
            for (int i = 0; i < iters; ++i) f();
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            best = std::fmin(best, 1000.0f * ms / iters);
        }
        return best;
    }
};

int main(int argc, char** argv) {
    int iters = 200;
    std::string csv;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else { std::fprintf(stderr, "usage: cutlass_gemm [--iters N] [--csv FILE]\n"); return 2; }
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (%d SMs), CUTLASS %d.%d.%d\n\n", prop.name, prop.multiProcessorCount, CUTLASS_MAJOR,
                CUTLASS_MINOR, CUTLASS_PATCH);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cublasHandle_t h;
    CB(cublasCreate(&h));
    CB(cublasSetStream(h, s));
    CB(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    Timer timer;

    const Impl impls[] = {
        {"cutlass_f16_tc_128x128", true, 128, 128, f16_impl<128, 128, 64, 64>, nullptr},
        {"cutlass_f16_tc_64x64", true, 64, 64, f16_impl<64, 64, 32, 32>, nullptr},
        {"cutlass_f32_simt_64x64", false, 64, 64, nullptr, f32_impl},
    };
    struct Layer { const char* name; int N, K; };
    const Layer layers[] = {{"QKV", 384, 128}, {"FFN1", 512, 128}, {"FFN2", 128, 512}};
    const int batches[] = {1, 10, 64, 256};

    FILE* f = csv.empty() ? nullptr : std::fopen(csv.c_str(), "w");
    if (f) std::fprintf(f, "gpu,layer,sentences,M,N,K,impl,act,us,gflops,pct_cublas_same_precision,blocks,max_rel_err\n");
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1, 1);
    int failures = 0;

    for (const Layer& L : layers)
        for (int B : batches) {
            const int M = B * 32, N = L.N, K = L.K;
            std::vector<float> hA((size_t)M * K), hW((size_t)K * N), hb(N);
            for (auto& x : hA) x = u(rng);
            for (auto& x : hW) x = 0.1f * u(rng);
            for (auto& x : hb) x = u(rng);
            // Round inputs to FP16 once so FP16 and FP32 paths see the same values.
            std::vector<half_t> hA16(hA.size()), hW16(hW.size()), hb16(N);
            for (size_t i = 0; i < hA.size(); ++i) hA[i] = float(hA16[i] = half_t(hA[i]));
            for (size_t i = 0; i < hW.size(); ++i) hW[i] = float(hW16[i] = half_t(hW[i]));
            for (int i = 0; i < N; ++i) hb[i] = float(hb16[i] = half_t(hb[i]));
            // CPU reference (double accumulate) for both activations
            std::vector<double> ref((size_t)M * N), mag((size_t)M * N);
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double acc = hb[n], ab = std::fabs(hb[n]);
                    for (int k = 0; k < K; ++k) {
                        double p = (double)hA[(size_t)m * K + k] * hW[(size_t)k * N + n];
                        acc += p, ab += std::fabs(p);
                    }
                    ref[(size_t)m * N + n] = acc, mag[(size_t)m * N + n] = ab;
                }

            float *A, *W, *b, *Dd;
            half_t *A16, *W16, *b16, *D16;
            CK(cudaMalloc(&A, hA.size() * 4)); CK(cudaMalloc(&W, hW.size() * 4));
            CK(cudaMalloc(&b, N * 4)); CK(cudaMalloc(&Dd, (size_t)M * N * 4));
            CK(cudaMalloc(&A16, hA.size() * 2)); CK(cudaMalloc(&W16, hW.size() * 2));
            CK(cudaMalloc(&b16, N * 2)); CK(cudaMalloc(&D16, (size_t)M * N * 2));
            CK(cudaMemcpy(A, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(W, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(b, hb.data(), N * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(A16, hA16.data(), hA.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(W16, hW16.data(), hW.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(b16, hb16.data(), N * 2, cudaMemcpyHostToDevice));

            // cuBLAS baselines, GEMM only (no bias): row-major C = A*W computed as C^T = W^T * A^T.
            const float one = 1.0f, zero = 0.0f;
                    float t_sgemm = timer.us([&] {
                CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, W, N, A, K, &zero, Dd, N));
            }, iters, s);
            float t_hgemm = timer.us([&] {
                // FP16 in/out with FP32 accumulation, the same contract as the CUTLASS kernels
                CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, W16, CUDA_R_16F, N, A16, CUDA_R_16F, K,
                                &zero, D16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }, iters, s);
            const double flops = 2.0 * M * N * K;
            std::printf("%s %3d sentence(s) M=%-5d N=%-4d K=%-4d  cuBLAS SGEMM %8.2f us (%7.1f GFLOP/s)  "
                        "HGEMM %8.2f us (%7.1f GFLOP/s)\n", L.name, B, M, N, K, t_sgemm, flops / (t_sgemm * 1e3),
                        t_hgemm, flops / (t_hgemm * 1e3));
            if (f) {
                std::fprintf(f, "\"%s\",%s,%d,%d,%d,%d,cublas_sgemm,none,%.3f,%.1f,100.0,,\n", prop.name, L.name, B,
                             M, N, K, t_sgemm, flops / (t_sgemm * 1e3));
                std::fprintf(f, "\"%s\",%s,%d,%d,%d,%d,cublas_hgemm,none,%.3f,%.1f,100.0,,\n", prop.name, L.name, B,
                             M, N, K, t_hgemm, flops / (t_hgemm * 1e3));
            }

            for (const Impl& im : impls)
                for (Act act : {kNone, kGelu}) {
                    auto launch = [&] {
                        if (im.fp16) im.f16(A16, W16, b16, D16, M, N, K, act, s);
                        else im.f32(A, W, b, Dd, M, N, K, act, s);
                    };
                    launch();
                    CK(cudaStreamSynchronize(s));
                    CK(cudaGetLastError());
                    // check against the double-precision reference
                    std::vector<float> out((size_t)M * N);
                    if (im.fp16) {
                        std::vector<half_t> o16((size_t)M * N);
                        CK(cudaMemcpy(o16.data(), D16, o16.size() * 2, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < out.size(); ++i) out[i] = float(o16[i]);
                    } else {
                        CK(cudaMemcpy(out.data(), Dd, out.size() * 4, cudaMemcpyDeviceToHost));
                    }
                    double err = 0;
                    for (size_t i = 0; i < out.size(); ++i) {
                        double r = act == kGelu ? gelu_ref((float)ref[i]) : ref[i];
                        double scale = std::fmax(1.0, mag[i]);
                        err = std::fmax(err, std::fabs(out[i] - r) / scale);
                    }
                    const double tol = im.fp16 ? 4e-3 : 1e-5;
                    if (!(err < tol)) {
                        ++failures;
                        std::printf("    FAIL %s act=%d max_rel_err=%.2e\n", im.name, (int)act, err);
                    }
                    float t = timer.us(launch, iters, s);
                    float base = im.fp16 ? t_hgemm : t_sgemm;
                    long blocks = (long)((M + im.tile_m - 1) / im.tile_m) * ((N + im.tile_n - 1) / im.tile_n);
                    std::printf("    %-24s %-5s %8.2f us %8.1f GFLOP/s %6.1f%% of cuBLAS %s  %4ld blocks  err %.1e\n",
                                im.name, act == kGelu ? "+gelu" : "+bias", t, flops / (t * 1e3), 100.0 * base / t,
                                im.fp16 ? "HGEMM" : "SGEMM", blocks, err);
                    if (f)
                        std::fprintf(f, "\"%s\",%s,%d,%d,%d,%d,%s,%s,%.3f,%.1f,%.1f,%ld,%.2e\n", prop.name, L.name, B,
                                     M, N, K, im.name, act == kGelu ? "bias+gelu" : "bias", t, flops / (t * 1e3),
                                     100.0 * base / t, blocks, err);
                }
            std::printf("\n");
            cudaFree(A), cudaFree(W), cudaFree(b), cudaFree(Dd);
            cudaFree(A16), cudaFree(W16), cudaFree(b16), cudaFree(D16);
        }
    if (f) std::fclose(f), std::printf("wrote %s\n", csv.c_str());
    std::printf("%d correctness failure(s)\n", failures);
    cublasDestroy(h);
    return failures ? 1 : 0;
}
