"""Turn the CSVs from bench_triton.py and cutlass_gemm into one Markdown summary.

  python torch_triton/summarize.py --results results --out results/TRITON_CUTLASS_SUMMARY.md
"""
import argparse
import csv
import os


def read(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/TRITON_CUTLASS_SUMMARY.md")
    a = ap.parse_args()
    md = ["# Triton and CUTLASS results\n"]
    for f in ["triton/env.txt"]:
        p = os.path.join(a.results, f)
        if os.path.exists(p):
            md.append("```\n" + open(p).read().strip() + "\n```\n")

    g = read(os.path.join(a.results, "triton/gemm.csv"))
    hand = read(os.path.join(a.results, "triton/handwritten_cuda_gemm.csv"))
    cut = read(os.path.join(a.results, "cutlass/cutlass_gemm.csv"))

    md.append("## GEMM throughput (GFLOP/s, % of cuBLAS at the same precision; Triton/cuBLAS timed as CUDA-graph replays)\n")
    rows = []
    for layer in ["QKV", "FFN1", "FFN2"]:
        for B in ["1", "10", "64", "256"]:
            def pick(rs, **kw):
                for r in rs:
                    if all(r.get(k) == v for k, v in kw.items()):
                        return r
                return None
            c32 = pick(g, layer=layer, sentences=B, dtype="float32", impl="cublas")
            t32 = pick(g, layer=layer, sentences=B, dtype="float32", impl="triton")
            c16 = pick(g, layer=layer, sentences=B, dtype="float16", impl="cublas")
            t16 = pick(g, layer=layer, sentences=B, dtype="float16", impl="triton")
            r64 = pick(hand, layer=layer, sentences=B, gemm="reg64")
            cf16 = [r for r in cut if r["layer"] == layer and r["sentences"] == B and r["act"] == "bias"
                    and r["impl"].startswith("cutlass_f16")]
            cf16 = max(cf16, key=lambda r: float(r["gflops"])) if cf16 else None
            cf32 = pick(cut, layer=layer, sentences=B, impl="cutlass_f32_simt_64x64", act="bias")
            fmt = lambda r, k="gflops_graph", p="pct_cublas_graph": f"{float(r[k]):.0f} ({float(r[p]):.0f}%)" if r else "–"
            rows.append([layer, B, c32["M"] if c32 else "", fmt(c32), fmt(t32),
                         fmt(r64, "gflops", "pct_cublas") if r64 else "–",
                         fmt(cf32, "gflops", "pct_cublas_same_precision") if cf32 else "–",
                         fmt(c16), fmt(t16),
                         (fmt(cf16, "gflops", "pct_cublas_same_precision") + " " + cf16["impl"][-7:]) if cf16 else "–"])
    md.append(table(["layer", "sentences", "M", "cuBLAS FP32", "Triton FP32", "hand reg64 FP32", "CUTLASS FP32 SIMT",
                     "cuBLAS FP16", "Triton FP16", "CUTLASS FP16 TC (best tile)"], rows))
    md.append("Triton and CUTLASS numbers include the fused bias; cuBLAS and reg64 rows are GEMM only. "
              "% columns compare with cuBLAS from the same run (Triton vs torch.matmul, CUTLASS vs cublasSgemm/GemmEx).\n")

    md.append("\n## Fused epilogue: bias + GELU inside the GEMM vs cuBLAS addmm followed by GELU (µs)\n")
    rows = []
    for r in g:
        if r["impl"] == "cublas_addmm+gelu" and r["layer"] == "FFN1":
            f = next(x for x in g if x["impl"] == "triton_fused_bias_gelu" and x["layer"] == "FFN1"
                     and x["sentences"] == r["sentences"] and x["dtype"] == r["dtype"])
            rows.append([r["dtype"], r["sentences"], r["us_graph"], f["us_graph"],
                         f"{float(r['us_graph']) / float(f['us_graph']):.2f}x", r["us"], f["us"]])
    md.append(table(["dtype", "sentences", "addmm + gelu (graph)", "Triton fused (graph)", "speedup",
                     "addmm + gelu (eager launch)", "Triton fused (eager launch)"], rows))

    md.append("\n## Launch overhead: eager-launch vs CUDA-graph time for the GEMM alone (µs)\n")
    rows = [[r["layer"], r["sentences"], r["dtype"], r["impl"], r["us"], r["us_graph"]]
            for r in g if r["impl"] in ("cublas", "triton")]
    md.append(table(["layer", "sentences", "dtype", "impl", "eager launch", "graph replay"], rows))

    att = read(os.path.join(a.results, "triton/attention.csv"))
    if att:
        md.append("\n## Attention (µs eager launch / µs CUDA graph, and max abs error vs eager)\n")
        rows = []
        for dtype in ["float32", "float16"]:
            for B in ["1", "10", "64", "256"]:
                rs = {r["impl"]: r for r in att if r["dtype"] == dtype and r["sentences"] == B}
                if rs:
                    rows.append([dtype, B] + [f"{rs[i]['us']} / {rs[i].get('us_graph', '–')} ({rs[i]['max_err_vs_eager']})" if i in rs else "–"
                                              for i in ["eager", "sdpa", "triton"]])
        md.append(table(["dtype", "sentences", "eager", "SDPA", "Triton"], rows))

    mod = read(os.path.join(a.results, "triton/model.csv"))
    if mod:
        md.append("\n## Whole model latency (µs per batch)\n")
        impls = ["eager", "torch.compile", "eager+cudagraph", "triton", "triton+cudagraph"]
        rows = []
        for dtype in ["float32", "float16"]:
            for B in ["1", "10", "64", "256"]:
                rs = {r["impl"]: r["us"] for r in mod if r["dtype"] == dtype and r["sentences"] == B}
                if rs:
                    rows.append([dtype, B] + [rs.get(i, "–") for i in impls])
        md.append(table(["dtype", "sentences"] + impls, rows))

    open(a.out, "w").write("\n".join(md))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
