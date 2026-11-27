"""Triton kernels for the BERT encoder block.

gemm_bias_act : C = act(A @ W + bias) [+ residual], one kernel, FP32 or FP16 inputs
                (FP16 uses tensor cores through tl.dot; accumulation is always FP32).
attention     : masked multi-head attention reading Q, K and V straight out of the
                fused QKV projection, FlashAttention-style (online softmax over key blocks).
"""
import torch
import triton
import triton.language as tl

ACT_NONE, ACT_GELU, ACT_TANH = 0, 1, 2


def _gemm_configs():
    cfgs = []
    for bm, bn, bk, w, s in [
        (32, 32, 32, 2, 2), (32, 64, 32, 4, 2), (64, 32, 32, 4, 2), (64, 64, 32, 4, 2),
        (64, 64, 64, 4, 3), (128, 64, 32, 4, 3), (64, 128, 32, 4, 3), (128, 128, 32, 8, 2),
    ]:
        cfgs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8},
                                  num_warps=w, num_stages=s))
    return cfgs


@triton.jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.autotune(configs=_gemm_configs(), key=["M", "N", "K", "IS_FP16"])
@triton.jit
def _gemm_bias_act_kernel(
    a_ptr, w_ptr, bias_ptr, res_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_wk, stride_wn, stride_rm, stride_cm,
    ACT: tl.constexpr, HAS_RES: tl.constexpr, IS_FP16: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    # Grouped launch order: GROUP_M row-blocks share each W column-block while it is hot in L2.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_in_group = GROUP_M * num_pid_n
    first_m = (pid // num_in_group) * GROUP_M
    group_m = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % num_in_group) % group_m
    pid_n = (pid % num_in_group) // group_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_ok = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_ok[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_ok[:, None] & (offs_n[None, :] < N), other=0.0)
        if IS_FP16:
            acc += tl.dot(a, w)                            # HMMA tensor cores, FP32 accumulate
        else:
            acc += tl.dot(a, w, input_precision="ieee")    # exact FP32 FMA, no TF32
        a_ptrs += BLOCK_K * stride_ak
        w_ptrs += BLOCK_K * stride_wk

    # Fused epilogue: bias, activation, residual, cast.
    n_ok = offs_n < N
    acc += tl.load(bias_ptr + offs_n, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    if ACT == 1:  # tanh-approximated GELU, same formula as the CPU reference
        acc = 0.5 * acc * (1.0 + _tanh(0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)))
    elif ACT == 2:
        acc = _tanh(acc)
    mask = (offs_m[:, None] < M) & n_ok[None, :]
    if HAS_RES:
        r = tl.load(res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :], mask=mask, other=0.0)
        acc += r.to(tl.float32)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], acc.to(c_ptr.dtype.element_ty), mask=mask)


def gemm_bias_act(a, w, bias, act=ACT_NONE, residual=None):
    """act(a @ w + bias) (+ residual). a: [M, K], w: [K, N] (row-major, like the course *_w_t.bin)."""
    assert a.is_cuda and a.dtype == w.dtype and a.shape[1] == w.shape[0]
    M, K = a.shape
    N = w.shape[1]
    assert w.stride(1) == 1 and a.stride(1) == 1
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    res = residual if residual is not None else c
    if residual is not None:
        assert residual.shape == (M, N) and residual.stride(1) == 1
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _gemm_bias_act_kernel[grid](
        a, w, bias, res, c, M, N, K,
        a.stride(0), a.stride(1), w.stride(0), w.stride(1), res.stride(0), c.stride(0),
        ACT=act, HAS_RES=residual is not None, IS_FP16=a.dtype == torch.float16,
    )
    return c


@triton.jit
def _attention_kernel(
    qkv_ptr, out_ptr, lens_ptr, S, stride_qkv, stride_out,
    H: tl.constexpr, HD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IS_FP16: tl.constexpr,
):
    # One program = one (sentence, head, block of queries). Q, K, V are column slices of the
    # fused QKV output [B*S, 3*H*HD], so no transpose or copy is needed between kernels.
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    D: tl.constexpr = H * HD
    n_valid = tl.load(lens_ptr + b)                  # keys at positions >= mask are dropped
    row0 = b * S
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HD)
    q = tl.load(qkv_ptr + (row0 + offs_m)[:, None] * stride_qkv + h * HD + offs_d[None, :],
                mask=offs_m[:, None] < S, other=0.0)

    m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HD), dtype=tl.float32)
    for start in range(0, S, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        kv_rows = (row0 + offs_n)[:, None] * stride_qkv
        k = tl.load(qkv_ptr + kv_rows + D + h * HD + offs_d[None, :], mask=offs_n[:, None] < S, other=0.0)
        if IS_FP16:
            s = tl.dot(q, tl.trans(k))
        else:
            s = tl.dot(q, tl.trans(k), input_precision="ieee")
        # Course model: p = exp(1 + score / 8); the +1 cancels in the normalization.
        s = 1.0 + s * 0.125
        s = tl.where(offs_n[None, :] < n_valid, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)                  # rescale what was accumulated so far
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(qkv_ptr + kv_rows + 2 * D + h * HD + offs_d[None, :], mask=offs_n[:, None] < S, other=0.0)
        if IS_FP16:
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        else:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(out_ptr + (row0 + offs_m)[:, None] * stride_out + h * HD + offs_d[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=offs_m[:, None] < S)


def attention(qkv, lens, seq, heads, head_dim, block_m=32, block_n=16):
    """qkv: [B*seq, 3*heads*head_dim]; lens: int32 [B] real tokens per sentence."""
    BS = qkv.shape[0]
    B = BS // seq
    out = torch.empty((BS, heads * head_dim), device=qkv.device, dtype=qkv.dtype)
    grid = (triton.cdiv(seq, block_m), B * heads)
    _attention_kernel[grid](qkv, out, lens, seq, qkv.stride(0), out.stride(0),
                            H=heads, HD=head_dim, BLOCK_M=block_m, BLOCK_N=block_n,
                            IS_FP16=qkv.dtype == torch.float16, num_warps=4)
    return out
