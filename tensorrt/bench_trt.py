"""Accuracy and latency of the TensorRT engines against eager PyTorch, torch.compile and the Triton model,
all measured in the same session on the same GPU.

  python tensorrt/bench_trt.py --data data --dir results/tensorrt

Writes results/tensorrt/accuracy.csv, latency.csv and TENSORRT_SUMMARY.md.
Latency: best of 5 runs of 200 launches (CUDA events), each implementation both launched eagerly and
replayed from a CUDA graph. Inputs stay on the GPU; no host copies are timed.
"""
import argparse
import csv
import glob
import json
import os
import sys

import tensorrt as trt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "torch_triton"))
from bert_model import (D, LABELS, SEQ, EagerBert, TritonBert, load_sentences, load_weights,  # noqa: E402
                        make_batch, reference_fp64)
from bench_triton import graphed, time_us  # noqa: E402

BATCHES = [1, 10, 64, 256]
LOG = trt.Logger(trt.Logger.WARNING)


class TrtModel:
    """Runs a serialized engine on torch CUDA tensors (enqueueV3 on the current stream)."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.engine = trt.Runtime(LOG).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.out = {}

    def __call__(self, x, m):
        B = x.shape[0]
        if B not in self.out:
            self.out[B] = torch.empty(B, 2, device="cuda", dtype=torch.float32)
        self.ctx.set_input_shape("x", tuple(x.shape))
        self.ctx.set_input_shape("masks", tuple(m.shape))
        self.ctx.set_tensor_address("x", x.data_ptr())
        self.ctx.set_tensor_address("masks", m.data_ptr())
        self.ctx.set_tensor_address("logits", self.out[B].data_ptr())
        assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.out[B]


def main(a):
    w = load_weights(a.data)
    x10, m10 = load_sentences(a.data)
    ref = reference_fp64(w, x10, m10)
    labels = torch.tensor(LABELS)

    eager32 = EagerBert(w).eval()
    eager16 = EagerBert(w, dtype=torch.float16).eval()
    compiled = torch.compile(EagerBert(w).eval())
    triton32 = TritonBert(w)
    impls = {"eager_fp32": lambda x, m: eager32(x, m),
             "eager_fp16": lambda x, m: eager16(x.half(), m),
             "torch_compile_fp32": lambda x, m: compiled(x, m),
             "triton_fp32": lambda x, m: triton32(x, m)}
    for p in sorted(glob.glob(os.path.join(a.dir, "bert_*.engine"))):
        name = "trt_" + os.path.basename(p)[5:-7]
        impls[name] = TrtModel(p)

    # ---------------------------------------------------------------- accuracy on the 10 sentences
    acc_rows = []
    xg, mg = x10.cuda(), m10.cuda()
    with torch.no_grad():
        for name, fn in impls.items():
            logits = fn(xg, mg).float().cpu()
            torch.cuda.synchronize()
            acc_rows.append(dict(impl=name,
                                 correct=int((logits.argmax(1) == labels).sum()),
                                 agree_fp64=int((logits.argmax(1) == ref.argmax(1)).sum()),
                                 max_abs_logit_err=f"{(logits.double() - ref).abs().max().item():.3e}"))
            print(acc_rows[-1])

    # ---------------------------------------------------------------- latency
    lat_rows = []
    with torch.no_grad():
        for B in BATCHES:
            xb, mb = make_batch(x10, m10, B)
            xb, mb = xb.cuda(), mb.cuda()
            xh = xb.half()
            for name, fn in impls.items():
                xin = xh if name == "eager_fp16" else xb
                call = (lambda f=fn, xi=xin: f(xi, mb)) if name != "eager_fp16" else (lambda: eager16(xh, mb))
                row = dict(batch=B, impl=name, us=f"{time_us(call):.1f}")
                try:
                    row["us_graph"] = f"{time_us(graphed(call)):.1f}"
                except Exception as e:  # some paths may not be capturable; record and continue
                    row["us_graph"] = ""
                    print(f"  graph capture failed for {name} B={B}: {e!r}")
                lat_rows.append(row)
                print(row)

    os.makedirs(a.dir, exist_ok=True)
    for fname, rows in [("accuracy.csv", acc_rows), ("latency.csv", lat_rows)]:
        with open(os.path.join(a.dir, fname), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    summarize(a.dir, acc_rows, lat_rows)


def summarize(d, acc_rows, lat_rows):
    env = open(os.path.join(d, "env.txt")).read().strip() if os.path.exists(os.path.join(d, "env.txt")) else ""
    layers = {}
    if os.path.exists(os.path.join(d, "engine_layers.json")):
        layers = json.load(open(os.path.join(d, "engine_layers.json")))
    L = ["# TensorRT engines for the BERT block", "", "```", env, "```", "",
         "## Accuracy on the 10 course sentences (FP64 reference)", "",
         "| impl | correct /10 | agrees with FP64 /10 | max abs logit error |", "|---|---|---|---|"]
    L += [f"| {r['impl']} | {r['correct']} | {r['agree_fp64']} | {r['max_abs_logit_err']} |" for r in acc_rows]
    if layers:
        L += ["", "## Engine layers after TensorRT fusion (batch 64 profile)", "",
              "| engine | layers |", "|---|---|"] + [f"| {k} | {v} |" for k, v in layers.items()]
    impls = list(dict.fromkeys(r["impl"] for r in lat_rows))
    for col, title in [("us", "eager launch"), ("us_graph", "CUDA graph replay")]:
        L += ["", f"## Latency per forward pass, µs ({title})", "",
              "| impl | " + " | ".join(f"B={b}" for b in BATCHES) + " |", "|---" * (len(BATCHES) + 1) + "|"]
        for i in impls:
            vals = {r["batch"]: r[col] for r in lat_rows if r["impl"] == i}
            L.append(f"| {i} | " + " | ".join(vals.get(b, "") or "–" for b in BATCHES) + " |")
    path = os.path.join(d, "TENSORRT_SUMMARY.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dir", default="results/tensorrt")
    main(ap.parse_args())
