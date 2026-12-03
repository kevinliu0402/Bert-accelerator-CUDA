"""Export the course BERT block (EagerBert, FP32) to ONNX with a dynamic batch dimension.

  python tensorrt/export_onnx.py --data data --out results/tensorrt/bert.onnx

Inputs : x [B, 32, 128] float32, masks [B] int32 (number of valid tokens)
Output : logits [B, 2] float32
"""
import argparse
import inspect
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "torch_triton"))
from bert_model import EagerBert, load_sentences, load_weights, reference_fp64  # noqa: E402

OPSET = 17


def export(data, out):
    w = load_weights(data)
    model = EagerBert(w, device="cpu").eval()
    x, m = load_sentences(data)
    kw = dict(input_names=["x", "masks"], output_names=["logits"], opset_version=OPSET,
              dynamic_axes={"x": {0: "batch"}, "masks": {0: "batch"}, "logits": {0: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False  # TorchScript exporter: stable dynamic batch on every torch version
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (x, m), out, **kw)
        err = (model(x, m).double() - reference_fp64(w, x, m)).abs().max().item()
    print(f"wrote {out}  (eager FP32 vs FP64 reference: max |logit error| {err:.2e})")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/tensorrt/bert.onnx")
    a = ap.parse_args()
    export(a.data, a.out)
