"""Correctness tests for the Triton kernels and the TritonBert model.

  python torch_triton/test_triton.py --data data
Exits non-zero if any check fails.
"""
import argparse
import sys

import torch

from bert_model import (CLASSES, D, HD, HEADS, LABELS, SEQ, EagerBert, TritonBert, load_sentences,
                        load_weights, make_batch, reference_fp64)
from kernels import ACT_GELU, ACT_NONE, ACT_TANH, attention, gemm_bias_act

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def ref_gemm(a, w, b, act, res=None):
    c = a.double() @ w.double() + b.double()
    if act == ACT_GELU:
        c = 0.5 * c * (1 + torch.tanh(0.7978845608028654 * (c + 0.044715 * c ** 3)))
    elif act == ACT_TANH:
        c = torch.tanh(c)
    if res is not None:
        c = c + res.double()
    return c


def test_gemm():
    g = torch.Generator(device="cuda").manual_seed(0)
    # Shapes on and off the tile grid, including the 1-row pooler and 2-column classifier.
    shapes = [(32, 512, 128), (32, 128, 512), (2048, 512, 128), (100, 384, 128), (37, 70, 50), (1, 2, 128), (8, 128, 128)]
    for dtype, tol in [(torch.float32, 1e-4), (torch.float16, 2e-2)]:
        for (M, N, K) in shapes:
            for act in (ACT_NONE, ACT_GELU, ACT_TANH):
                for with_res in (False, True):
                    a = torch.randn(M, K, device="cuda", generator=g).to(dtype)
                    w = (0.1 * torch.randn(K, N, device="cuda", generator=g)).to(dtype)
                    b = torch.randn(N, device="cuda", generator=g).to(dtype)
                    r = torch.randn(M, N, device="cuda", generator=g).to(dtype) if with_res else None
                    c = gemm_bias_act(a, w, b, act, r).double()
                    ref = ref_gemm(a, w, b, act, r)
                    # error relative to the magnitude of the dot product terms (sum |a*w|)
                    scale = (a.double().abs() @ w.double().abs() + b.double().abs()).clamp_min(1.0)
                    if r is not None:
                        scale = scale + r.double().abs()
                    err = ((c - ref).abs() / scale).max().item()
                    check(f"gemm {str(dtype)[6:]} M={M} N={N} K={K} act={act} res={with_res}", err < tol,
                          f"rel_err={err:.2e}")


def test_attention(x10, m10):
    g = torch.Generator(device="cuda").manual_seed(1)
    for dtype, tol in [(torch.float32, 1e-5), (torch.float16, 1e-2)]:
        B = 10
        qkv = (0.5 * torch.randn(B * SEQ, 3 * D, device="cuda", generator=g)).to(dtype)
        lens = m10.cuda()
        out = attention(qkv, lens, SEQ, HEADS, HD).double().view(B, SEQ, D)
        q, k, v = qkv.double().view(B, SEQ, 3, HEADS, HD).unbind(2)
        ref = torch.empty(B, SEQ, D, dtype=torch.float64, device="cuda")
        for b in range(B):
            for h in range(HEADS):
                e = torch.exp(1 + q[b, :, h] @ k[b, :, h].T / 8)
                e[:, int(lens[b]):] = 0
                ref[b, :, h * HD:(h + 1) * HD] = (e / e.sum(1, keepdim=True)) @ v[b, :, h]
        err = (out - ref).abs().max().item()
        check(f"attention {str(dtype)[6:]} masked, online softmax over 2 key blocks", err < tol, f"max_err={err:.2e}")


def test_model(w, x10, m10):
    ref = reference_fp64(w, x10, m10)
    ref_pred = ref.argmax(1).tolist()
    check("fp64 reference predicts 10/10", ref_pred == LABELS, str(ref_pred))
    xs, ms = x10.cuda(), m10.cuda()
    for dtype, tol in [(torch.float32, 1e-4), (torch.float16, 5e-2)]:
        for name, model in [("eager", EagerBert(w, dtype=dtype)), ("triton", TritonBert(w, dtype=dtype))]:
            with torch.no_grad():
                logits = model(xs.to(dtype), ms).double().cpu()
            err = (logits - ref).abs().max().item()
            pred = logits.argmax(1).tolist()
            acc = sum(int(p == l) for p, l in zip(pred, LABELS))
            check(f"{name} {str(dtype)[6:]} model", acc == 10 and err < tol, f"{acc}/10 correct, max_logit_err={err:.2e}")
    # Batched: 64 copies must give the same logits as the 10-sentence batch
    xb, mb = make_batch(x10, m10, 64)
    with torch.no_grad():
        lb = TritonBert(w)(xb.cuda(), mb.cuda()).cpu()
    err = (lb - ref[torch.arange(64) % 10].float()).abs().max().item()
    check("triton fp32 batch of 64", err < 1e-4, f"max_logit_err={err:.2e}")
    # Works under torch.compile as a custom op (no graph breaks needed)
    try:
        comp = torch.compile(TritonBert(w), fullgraph=True)
        with torch.no_grad():
            lc = comp(xs, ms).double().cpu()
        check("triton custom ops under torch.compile(fullgraph=True)", (lc - ref).abs().max().item() < 1e-4)
    except Exception as e:  # report, do not hide
        check("triton custom ops under torch.compile(fullgraph=True)", False, repr(e)[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    print(torch.cuda.get_device_name(), "torch", torch.__version__)
    import triton
    print("triton", triton.__version__)
    w = load_weights(a.data)
    x10, m10 = load_sentences(a.data)
    test_gemm()
    test_attention(x10, m10)
    test_model(w, x10, m10)
    print(f"\n{len(FAILS)} failure(s)")
    for f in FAILS:
        print("  FAIL", f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
