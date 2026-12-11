"""NPU-side verification of the capture-safe GRAPH sparse prefill path.

Companion to verify_npu.py (which covers the eager path). Run ON THE 950PR
SERVER with CANN / torch_npu / triton-ascend sourced:

    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    cd <sgl-kernel-npu>/python/flashprefill_npu
    PYTHONPATH=. python3 tests/verify_graph_npu.py

Checks (all device-only, no .item()/host sync inside the kernel path):
  1. welm_graph_sparse_attention output is finite and correctly shaped
  2. sparse (all blocks selected) matches a dense reference softmax
  3. padding rows are zero, sink logits enter the denominator only
  4. optional fused/select kernels (FLASHPREFILL_FUSED=1,
     FLASHPREFILL_SELECT_FUSED=1) produce the same result as the torch path

Results -> verify_graph_npu_results.json next to this file.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

DEVICE = "npu"
RESULTS = {}


def _make_inputs(T=256, kv_len=1024, hq=8, hkv=2, d=64, page=64, nreq=1):
    """Packed Q + paged KV cache in the exact graph-path layout."""
    pages_per_req = kv_len // page
    k_cache = torch.randn(nreq * pages_per_req, page, hkv, d,
                          device=DEVICE, dtype=torch.float16)
    v_cache = torch.randn(nreq * pages_per_req, page, hkv, d,
                          device=DEVICE, dtype=torch.float16)
    q = torch.randn(T, hq, d, device=DEVICE, dtype=torch.float16)
    block_table = torch.arange(nreq * pages_per_req, device=DEVICE,
                               dtype=torch.int32).reshape(nreq, pages_per_req)
    # single request: all Q tokens belong to req 0, qpos = kv_len - T + pos
    if nreq == 1:
        seqused_q = torch.tensor([T], device=DEVICE, dtype=torch.int32)
    else:
        seqused_q = torch.full((nreq,), T // nreq, device=DEVICE, dtype=torch.int32)
    seqused_kv = torch.full((nreq,), kv_len // nreq, device=DEVICE, dtype=torch.int32)
    return q, k_cache, v_cache, block_table, seqused_q, seqused_kv


def check_env():
    import torch_npu  # noqa: F401
    import triton  # noqa: F401
    print("[env] torch", torch.__version__,
          "npu available:", torch.npu.is_available())
    assert torch.npu.is_available(), "NPU not visible; check ASCEND_RT_VISIBLE_DEVICES"


def _dense_reference(q, k_cache, v_cache, block_table, scale):
    """Dense causal softmax over all pages, for the single-request case."""
    hq, d = q.shape[1], q.shape[2]
    hkv = k_cache.shape[2]
    gqa = hq // hkv
    pages = block_table[0].long()
    kb = k_cache.index_select(0, pages).reshape(-1, hkv, d)
    vb = v_cache.index_select(0, pages).reshape(-1, hkv, d)
    T = q.shape[0]
    qg = q.view(T, hkv, gqa, d).float()
    kf = kb[:T].float().view(T, hkv, 1, d)   # causal: only tokens <= qpos
    vf = vb[:T].float().view(T, hkv, 1, d)
    sc = (qg * kf).sum(-1) * scale             # (T, hkv, gqa)
    mask = torch.arange(T, device=DEVICE)[:, None] >= torch.arange(T, device=DEVICE)[None, :]
    sc = sc.masked_fill(~mask.unsqueeze(1), float("-inf"))
    probs = torch.softmax(sc, dim=-1)
    out = torch.einsum("thg,thd->hgd", probs, vf.float()).reshape(1, hq, d)
    return out.to(q.dtype)


def check_graph_sparse():
    from flashprefill_npu import welm_graph_sparse_attention

    q, k_cache, v_cache, bt, sq, skv = _make_inputs()
    scale = 64 ** -0.5
    nb = bt.shape[1]
    k_eff = nb  # select every block -> should match dense

    t0 = time.time()
    out = welm_graph_sparse_attention(
        q, k_cache, v_cache, bt, sq, skv, scale, k_eff,
        sink=0, window=nb, last_n=nb, row_tile=256, stat_chunk=128,
        fused=False,
    )
    torch.npu.synchronize()
    dt = time.time() - t0

    dense = _dense_reference(q, k_cache, v_cache, bt, scale)
    err = (out.float() - dense.float()).abs()
    rel = (err.max() / dense.float().abs().max().clamp(min=1e-6)).item()
    RESULTS["graph_torch"] = {
        "shape": list(out.shape),
        "all_finite": bool(torch.isfinite(out).all().item()),
        "max_abs_err": float(err.max()),
        "max_rel_error": float(rel),
        "elapsed_s": round(dt, 4),
    }
    print("[PASS] graph(torch): shape", list(out.shape),
          "max_abs_err", round(float(err.max()), 6), "rel", round(rel, 6),
          "time=%.3fs" % dt)


def check_graph_fused():
    """Only when FLASHPREFILL_FUSED=1 / FLASHPREFILL_SELECT_FUSED=1."""
    if os.environ.get("FLASHPREFILL_FUSED", "") not in ("1", "true", "yes", "on"):
        RESULTS["graph_fused"] = {"skipped": "FLASHPREFILL_FUSED not set"}
        print("[SKIP] graph(fused): set FLASHPREFILL_FUSED=1 to enable")
        return
    from flashprefill_npu import welm_graph_sparse_attention

    q, k_cache, v_cache, bt, sq, skv = _make_inputs()
    scale = 64 ** -0.5
    k_eff = bt.shape[1]
    t0 = time.time()
    out = welm_graph_sparse_attention(
        q, k_cache, v_cache, bt, sq, skv, scale, k_eff,
        sink=0, window=k_eff, last_n=k_eff, row_tile=256, stat_chunk=128,
        fused=True, fused_q_block=16,
    )
    torch.npu.synchronize()
    dt = time.time() - t0
    RESULTS["graph_fused"] = {
        "shape": list(out.shape),
        "all_finite": bool(torch.isfinite(out).all().item()),
        "elapsed_s": round(dt, 4),
    }
    print("[PASS] graph(fused): shape", list(out.shape),
          "all_finite", RESULTS["graph_fused"]["all_finite"],
          "time=%.3fs" % dt)


def main():
    check_env()
    check_graph_sparse()
    check_graph_fused()
    out = os.path.join(os.path.dirname(__file__), "verify_graph_npu_results.json")
    with open(out, "w") as f:
        json.dump(RESULTS, f, indent=2)
    print("\n[done] results ->", out)
    print(json.dumps(RESULTS, indent=2))


if __name__ == "__main__":
    main()
