"""The course BERT block in PyTorch, three ways:

reference_fp64 : float64 CPU model, line-for-line the same math as src/cpu_ref.cpp (FP32 path).
EagerBert      : idiomatic PyTorch (nn.Module, torch.matmul); also the input to torch.compile.
TritonBert     : the same forward pass as 7 Triton kernels, exposed as PyTorch custom ops
                 (torch.library) so it composes with autograd-free inference, CUDA graphs and
                 torch.compile like any other op.
"""
import math
import os

import numpy as np
import torch

from kernels import ACT_GELU, ACT_NONE, ACT_TANH, attention, gemm_bias_act

SEQ, D, HEADS, HD, FFN, CLASSES = 32, 128, 2, 64, 512, 2
SENTENCES = ["love", "happy", "great", "thoughtful", "confident", "slow", "boring", "noisy", "cringe", "hollow"]
MASKS = [10, 19, 21, 11, 8, 19, 22, 10, 13, 12]
LABELS = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]

_FILES = {  # name -> (file, shape); matrices are stored [in][out]
    "qw": ("query_w_t", (D, D)), "qb": ("query_b", (D,)), "kw": ("key_w_t", (D, D)), "kb": ("key_b", (D,)),
    "vw": ("value_w_t", (D, D)), "vb": ("value_b", (D,)), "dw": ("dense_w_t", (D, D)), "db": ("dense_b", (D,)),
    "f1w": ("ffn1_w_t", (D, FFN)), "f1b": ("ffn1_b", (FFN,)), "f2w": ("ffn2_w_t", (FFN, D)), "f2b": ("ffn2_b", (D,)),
    "pw": ("pooler_w_t", (D, D)), "pb": ("pooler_b", (D,)), "cw": ("classifier_w_t", (D, CLASSES)),
    "cb": ("classifier_b", (CLASSES,)),
}


def load_weights(data_dir):
    w = {}
    for k, (f, shape) in _FILES.items():
        a = np.fromfile(os.path.join(data_dir, f + ".bin"), dtype=np.float32)
        assert a.size == int(np.prod(shape)), (f, a.size)
        w[k] = torch.from_numpy(a.reshape(shape).copy())
    return w


def load_sentences(data_dir):
    xs = [np.fromfile(os.path.join(data_dir, s + ".bin"), dtype=np.float32).reshape(SEQ, D) for s in SENTENCES]
    return torch.from_numpy(np.stack(xs)), torch.tensor(MASKS, dtype=torch.int32)


def make_batch(x10, m10, batch):
    """Repeat the 10 test sentences to any batch size."""
    idx = torch.arange(batch) % 10
    return x10[idx].contiguous(), m10[idx].contiguous()


def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def reference_fp64(w, x, masks):
    """x: [B, S, D] -> logits [B, 2], float64 on CPU."""
    w = {k: v.double() for k, v in w.items()}
    x = x.double()
    B = x.shape[0]
    q, k, v = x @ w["qw"] + w["qb"], x @ w["kw"] + w["kb"], x @ w["vw"] + w["vb"]
    out = torch.empty_like(q)
    for b in range(B):
        for h in range(HEADS):
            sl = slice(h * HD, (h + 1) * HD)
            score = q[b, :, sl] @ k[b, :, sl].T
            e = torch.exp(1.0 + score / 8.0)
            e[:, int(masks[b]):] = 0.0
            out[b, :, sl] = (e / e.sum(1, keepdim=True)) @ v[b, :, sl]
    r1 = x + out @ w["dw"] + w["db"]
    r2 = r1 + gelu(r1 @ w["f1w"] + w["f1b"]) @ w["f2w"] + w["f2b"]
    pooled = torch.tanh(r2[:, 0] @ w["pw"] + w["pb"])
    return pooled @ w["cw"] + w["cb"]


class EagerBert(torch.nn.Module):
    """Plain PyTorch, batched, on any device and dtype."""

    def __init__(self, w, device="cuda", dtype=torch.float32):
        super().__init__()
        for k, v in w.items():
            self.register_buffer(k, v.to(device=device, dtype=dtype))

    def forward(self, x, masks):  # x: [B, S, D], masks: int [B]
        B = x.shape[0]
        def heads(t):
            return t.view(B, SEQ, HEADS, HD).transpose(1, 2)        # [B, H, S, HD]
        q, k, v = heads(x @ self.qw + self.qb), heads(x @ self.kw + self.kb), heads(x @ self.vw + self.vb)
        score = 1.0 + (q @ k.transpose(-1, -2)) / 8.0
        keep = torch.arange(SEQ, device=x.device)[None, :] < masks[:, None].to(x.device)
        score = score.masked_fill(~keep[:, None, None, :], float("-inf"))
        attn = (torch.softmax(score.float(), -1).to(x.dtype) @ v).transpose(1, 2).reshape(B, SEQ, D)
        r1 = x + attn @ self.dw + self.db
        r2 = r1 + torch.nn.functional.gelu(r1 @ self.f1w + self.f1b, approximate="tanh") @ self.f2w + self.f2b
        pooled = torch.tanh(r2[:, 0] @ self.pw + self.pb)
        return pooled @ self.cw + self.cb


# ---------------------------------------------------------------- custom ops
@torch.library.custom_op("bert_triton::gemm_bias_act", mutates_args=())
def op_gemm(a: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, act: int) -> torch.Tensor:
    return gemm_bias_act(a, w, bias, act)


@op_gemm.register_fake
def _(a, w, bias, act):
    return a.new_empty((a.shape[0], w.shape[1]))


@torch.library.custom_op("bert_triton::gemm_bias_residual", mutates_args=())
def op_gemm_res(a: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return gemm_bias_act(a, w, bias, ACT_NONE, residual)


@op_gemm_res.register_fake
def _(a, w, bias, residual):
    return a.new_empty((a.shape[0], w.shape[1]))


@torch.library.custom_op("bert_triton::attention", mutates_args=())
def op_attention(qkv: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    return attention(qkv, lens, SEQ, HEADS, HD)


@op_attention.register_fake
def _(qkv, lens):
    return qkv.new_empty((qkv.shape[0], D))


class TritonBert(torch.nn.Module):
    """7 kernels per forward: fused QKV GEMM, attention, dense+residual, FFN1+GELU,
    FFN2+residual, pooler+tanh, classifier."""

    def __init__(self, w, device="cuda", dtype=torch.float32):
        super().__init__()
        cv = lambda t: t.to(device=device, dtype=dtype).contiguous()
        self.wqkv = cv(torch.cat([w["qw"], w["kw"], w["vw"]], 1))   # [128, 384]: one GEMM for Q, K, V
        self.bqkv = cv(torch.cat([w["qb"], w["kb"], w["vb"]]))
        for k in ["dw", "db", "f1w", "f1b", "f2w", "f2b", "pw", "pb", "cw", "cb"]:
            setattr(self, k, cv(w[k]))
        self.dtype = dtype

    def forward(self, x, masks):
        B = x.shape[0]
        x2 = x.reshape(B * SEQ, D)
        qkv = op_gemm(x2, self.wqkv, self.bqkv, ACT_NONE)
        attn = op_attention(qkv, masks)
        r1 = op_gemm_res(attn, self.dw, self.db, x2)
        f1 = op_gemm(r1, self.f1w, self.f1b, ACT_GELU)
        r2 = op_gemm_res(f1, self.f2w, self.f2b, r1)
        cls = r2.view(B, SEQ, D)[:, 0].contiguous()
        pooled = op_gemm(cls, self.pw, self.pb, ACT_TANH)
        return op_gemm(pooled, self.cw, self.cb, ACT_NONE)
