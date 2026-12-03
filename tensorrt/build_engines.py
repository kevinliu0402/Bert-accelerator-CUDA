"""Build TensorRT engines for the BERT block from the ONNX export (dynamic batch 1..256).

  python tensorrt/build_engines.py --data data --onnx results/tensorrt/bert.onnx --out results/tensorrt

Engines:
  fp32        : TensorRT FP32 (TF32 disabled; T4 has no TF32 anyway)
  fp16        : FP16 allowed, TensorRT picks per-layer precision
  int8_calib  : implicit INT8 with an entropy calibrator (+FP16 fallback)
  int8_modelopt (optional, --modelopt): explicit Q/DQ INT8 from NVIDIA TensorRT Model Optimizer
                ONNX post-training quantization, then built with INT8+FP16
For each engine the layer list (after TensorRT fusion) is saved with the engine inspector.
Calibration uses the 10 course sentences, the only real inputs available; accuracy is measured on the
same 10, so INT8 accuracy here is an in-sample check, not a held-out result.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import tensorrt as trt
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "torch_triton"))
from bert_model import D, SEQ, load_sentences, make_batch  # noqa: E402

LOG = trt.Logger(trt.Logger.WARNING)
MIN_B, OPT_B, MAX_B = 1, 64, 256


# Implicit-INT8 calibrators were removed in TensorRT 11 (explicit Q/DQ only); keep them optional.
_CalibBase = getattr(trt, "IInt8EntropyCalibrator2", object)


class Calibrator(_CalibBase):
    def __init__(self, x, m, batch, cache):
        super().__init__()
        self.x, self.m = make_batch(x, m, batch)
        self.x, self.m = self.x.cuda(), self.m.cuda()
        self.batch, self.cache, self.done = batch, cache, False

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        if self.done:
            return None
        self.done = True
        return [int(self.x.data_ptr()) if n == "x" else int(self.m.data_ptr()) for n in names]

    def read_calibration_cache(self):
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache, "wb") as f:
            f.write(cache)


def build(onnx_path, out_path, mode, calib=None):
    builder = trt.Builder(LOG)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    net = builder.create_network(flags)
    parser = trt.OnnxParser(net, LOG)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    cfg.clear_flag(trt.BuilderFlag.TF32)
    prof = builder.create_optimization_profile()
    prof.set_shape("x", (MIN_B, SEQ, D), (OPT_B, SEQ, D), (MAX_B, SEQ, D))
    prof.set_shape("masks", (MIN_B,), (OPT_B,), (MAX_B,))
    cfg.add_optimization_profile(prof)
    if mode != "fp32":
        cfg.set_flag(trt.BuilderFlag.FP16)
    if mode.startswith("int8"):
        cfg.set_flag(trt.BuilderFlag.INT8)
    if calib is not None:
        cfg.int8_calibrator = calib
        cfg.set_calibration_profile(prof)
    t0 = time.time()
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError(f"engine build failed: {mode}")
    with open(out_path, "wb") as f:
        f.write(blob)
    print(f"built {out_path} in {time.time() - t0:.1f} s ({len(bytes(blob)) / 1024:.0f} KiB), "
          f"{net.num_layers} network layers")
    return out_path


def inspect_engine(engine_path, json_path):
    """Save the post-fusion layer list with per-layer precision where TensorRT reports it."""
    rt = trt.Runtime(LOG)
    with open(engine_path, "rb") as f:
        eng = rt.deserialize_cuda_engine(f.read())
    ctx = eng.create_execution_context()
    ctx.set_input_shape("x", (OPT_B, SEQ, D))
    ctx.set_input_shape("masks", (OPT_B,))
    insp = eng.create_engine_inspector()
    insp.execution_context = ctx
    info = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
    with open(json_path, "w") as f:
        json.dump(info, f, indent=1)
    layers = info.get("Layers", [])
    print(f"  {os.path.basename(engine_path)}: {len(layers)} engine layers -> {json_path}")
    return len(layers)


def modelopt_int8(onnx_path, out_onnx, x, m):
    from modelopt.onnx.quantization import quantize  # NVIDIA TensorRT Model Optimizer
    xb, mb = make_batch(x, m, OPT_B)
    quantize(onnx_path=onnx_path, quantize_mode="int8",
             calibration_data={"x": xb.numpy().astype(np.float32), "masks": mb.numpy().astype(np.int32)},
             output_path=out_onnx)
    print("wrote", out_onnx)
    return out_onnx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--onnx", default="results/tensorrt/bert.onnx")
    ap.add_argument("--out", default="results/tensorrt")
    ap.add_argument("--modelopt", action="store_true", help="also build an INT8 engine from ModelOpt Q/DQ ONNX")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("TensorRT", trt.__version__, "| GPU", torch.cuda.get_device_name(0))
    x, m = load_sentences(a.data)
    summary = {}
    modes = ["fp32", "fp16"] + (["int8_calib"] if _CalibBase is not object else [])
    for mode in modes:
        eng = os.path.join(a.out, f"bert_{mode}.engine")
        cal = Calibrator(x, m, OPT_B, os.path.join(a.out, "int8_calib.cache")) if mode == "int8_calib" else None
        try:
            build(a.onnx, eng, mode, cal)
            summary[mode] = inspect_engine(eng, os.path.join(a.out, f"layers_{mode}.json"))
        except Exception as e:  # keep going so one unsupported mode does not lose the others
            print(f"{mode} engine failed: {e!r}")
    if a.modelopt:
        try:
            q = modelopt_int8(a.onnx, os.path.join(a.out, "bert_int8_qdq.onnx"), x, m)
            eng = os.path.join(a.out, "bert_int8_modelopt.engine")
            build(q, eng, "int8_modelopt")
            summary["int8_modelopt"] = inspect_engine(eng, os.path.join(a.out, "layers_int8_modelopt.json"))
        except Exception as e:  # keep the other engines if ModelOpt is unavailable or fails
            print("ModelOpt INT8 skipped:", repr(e))
    with open(os.path.join(a.out, "engine_layers.json"), "w") as f:
        json.dump(summary, f, indent=1)
