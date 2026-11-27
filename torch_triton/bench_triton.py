"""Benchmarks: Triton vs cuBLAS GEMMs, fused epilogues, attention, and the whole model
(eager PyTorch, torch.compile, Triton, Triton + CUDA graph) on the course BERT block.

  python torch_triton/bench_triton.py --data data --out results/triton
"""
import argparse
import csv
import os

import torch
import torch.nn.functional as F

from bert_model import D, FFN, HD, HEADS, SEQ, EagerBert, TritonBert, load_sentences, load_weights, make_batch
from kernels import ACT_GELU, ACT_NONE, _gemm_bias_act_kernel, attention, gemm_bias_act

BATCHES = [1, 10, 64, 256]


def time_us(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(5):  # best of 5 runs of `iters` launches, as triton.testing does with quantiles
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, 1000.0 * s.elapsed_time(e) / iters)
    return best


def graphed(fn):
    """Capture fn once into a CUDA graph and return a replay function."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def write(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", path)


def bench_gemm(out):
    rows, cfg_lines = [], []
    layers = [("QKV", 3 * D, D), ("FFN1", FFN, D), ("FFN2", D, FFN)]
    for name, N, K in layers:
        for B in BATCHES:
            M = B * SEQ
            flops = 2.0 * M * N * K
            for dtype in (torch.float32, torch.float16):
                a = torch.randn(M, K, device="cuda").to(dtype)
                w = (0.1 * torch.randn(K, N, device="cuda")).to(dtype)
                b = torch.randn(N, device="cuda").to(dtype)
                fns = [("cublas", lambda: torch.matmul(a, w)),
                       ("triton", lambda: gemm_bias_act(a, w, b, ACT_NONE)),
                       # fused epilogue: bias + GELU in the GEMM vs cuBLAS addmm followed by a GELU kernel
                       ("cublas_addmm+gelu", lambda: F.gelu(torch.addmm(b, a, w), approximate="tanh")),
                       ("triton_fused_bias_gelu", lambda: gemm_bias_act(a, w, b, ACT_GELU))]
                # "us": eager launches (includes Python/launch overhead, which dominates small GEMMs);
                # "us_graph": the same call replayed from a CUDA graph, i.e. close to GPU time.
                t = {impl: time_us(fn) for impl, fn in fns}
                best = _gemm_bias_act_kernel.best_config
                cfg_lines.append(f"{name} B={B} {str(dtype)[6:]}: {best}")
                tg = {impl: time_us(graphed(fn)) for impl, fn in fns}
                for impl, _ in fns:
                    gemm_only = impl in ("cublas", "triton")
                    rows.append(dict(layer=name, sentences=B, M=M, N=N, K=K, dtype=str(dtype)[6:], impl=impl,
                                     us=round(t[impl], 3), gflops=round(flops / (t[impl] * 1e3), 1),
                                     pct_cublas=round(100 * t["cublas"] / t[impl], 1) if gemm_only else "",
                                     us_graph=round(tg[impl], 3), gflops_graph=round(flops / (tg[impl] * 1e3), 1),
                                     pct_cublas_graph=round(100 * tg["cublas"] / tg[impl], 1) if gemm_only else "",
                                     block=f"{best.kwargs['BLOCK_M']}x{best.kwargs['BLOCK_N']}x{best.kwargs['BLOCK_K']}"
                                     if impl.startswith("triton") else ""))
                print(f"{name:4s} B={B:3d} {str(dtype)[6:]:7s} graph: cuBLAS {tg['cublas']:8.2f} us  Triton "
                      f"{tg['triton']:8.2f} us ({100 * tg['cublas'] / tg['triton']:5.1f}%)  addmm+gelu "
                      f"{tg['cublas_addmm+gelu']:7.2f}  fused {tg['triton_fused_bias_gelu']:7.2f} | eager launch: "
                      f"cuBLAS {t['cublas']:7.2f}  Triton {t['triton']:7.2f}")
    write(os.path.join(out, "gemm.csv"), rows)
    open(os.path.join(out, "autotune_configs.txt"), "w").write("\n".join(cfg_lines) + "\n")


def bench_attention(out, x10, m10):
    rows = []
    for B in BATCHES:
        xb, mb = make_batch(x10, m10, B)
        lens = mb.cuda()
        for dtype in (torch.float32, torch.float16):
            qkv = (0.5 * torch.randn(B * SEQ, 3 * D, device="cuda")).to(dtype)
            q, k, v = (t.view(B, SEQ, HEADS, HD).transpose(1, 2) for t in qkv.split(D, 1))
            keep = (torch.arange(SEQ, device="cuda")[None, :] < lens[:, None])[:, None, None, :]

            def eager():
                s = (1.0 + q @ k.transpose(-1, -2) / 8.0).masked_fill(~keep, float("-inf"))
                return (torch.softmax(s.float(), -1).to(dtype) @ v).transpose(1, 2).reshape(B * SEQ, D)

            def sdpa():  # the +1 cancels in softmax, so this is the same attention
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep, scale=0.125)
                return o.transpose(1, 2).reshape(B * SEQ, D)

            ref = eager().float()
            for impl, fn in [("eager", eager), ("sdpa", sdpa), ("triton", lambda: attention(qkv, lens, SEQ, HEADS, HD))]:
                err = (fn().float() - ref).abs().max().item()
                rows.append(dict(sentences=B, dtype=str(dtype)[6:], impl=impl, us=round(time_us(fn), 3),
                                 us_graph=round(time_us(graphed(fn)), 3), max_err_vs_eager=f"{err:.1e}"))
            print("attention", rows[-3:])
    write(os.path.join(out, "attention.csv"), rows)


def bench_model(out, w, x10, m10):
    rows = []
    for dtype in (torch.float32, torch.float16):
        eager = EagerBert(w, dtype=dtype)
        trit = TritonBert(w, dtype=dtype)
        try:
            comp = torch.compile(EagerBert(w, dtype=dtype), mode="max-autotune-no-cudagraphs")
        except Exception as e:
            comp = None
            print("torch.compile unavailable:", e)
        for B in BATCHES:
            xb, mb = make_batch(x10, m10, B)
            x, m = xb.cuda().to(dtype), mb.cuda()
            impls = [("eager", lambda: eager(x, m)), ("triton", lambda: trit(x, m))]
            if comp is not None:
                impls.append(("torch.compile", lambda: comp(x, m)))
            impls.append(("eager+cudagraph", graphed(lambda: eager(x, m))))
            impls.append(("triton+cudagraph", graphed(lambda: trit(x, m))))
            with torch.no_grad():
                for impl, fn in impls:
                    try:
                        t = time_us(fn, iters=100)
                    except Exception as e:
                        print(impl, B, "failed:", repr(e)[:200])
                        continue
                    rows.append(dict(dtype=str(dtype)[6:], sentences=B, impl=impl, us=round(t, 2),
                                     us_per_sentence=round(t / B, 3)))
                    print(f"model {str(dtype)[6:]:7s} B={B:3d} {impl:18s} {t:9.2f} us")
    write(os.path.join(out, "model.csv"), rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/triton")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count, "SMs")
    w = load_weights(a.data)
    x10, m10 = load_sentences(a.data)
    with torch.no_grad():
        bench_gemm(a.out)
        bench_attention(a.out, x10, m10)
        bench_model(a.out, w, x10, m10)


if __name__ == "__main__":
    main()
