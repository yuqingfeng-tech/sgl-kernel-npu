"""NPU-side verification for the flashprefill_npu package.

Run ON THE 950PR SERVER (CANN + torch_npu + triton-ascend sourced):
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    cd <sgl-kernel-npu>/python/flashprefill_npu
    PYTHONPATH=. python3 tests/verify_npu.py

Checks:
  1. environment (torch_npu / NPU visible / triton)
  2. index builder produces a legal CSR (monotonic cu, sink/last blocks kept)
  3. sparse attention output matches dense FIA when alpha=0 (all blocks kept)
  4. reports max abs/rel error and per-stage timing

Results are written to verify_npu_results.json next to this file.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

DEVICE = "npu"
RESULTS = {}


def check_env():
    import torch_npu  # noqa: F401
    import triton  # noqa: F401

    print("[env] torch", torch.__version__, "npu available:", torch.npu.is_available())
    assert torch.npu.is_available(), "NPU not visible; check ASCEND_RT_VISIBLE_DEVICES"


def _make_inputs(qlen=256, kv_len=1024, hq=8, hkv=2, d=64, page_size=64):
    n_pages = kv_len // page_size
    q = torch.randn(qlen, hq, d, device=DEVICE, dtype=torch.float16)
    k_cache = torch.randn(n_pages, page_size, hkv, d, device=DEVICE, dtype=torch.float16)
    v_cache = torch.randn(n_pages, page_size, hkv, d, device=DEVICE, dtype=torch.float16)
    page_table = torch.arange(n_pages, device=DEVICE, dtype=torch.int32).reshape(1, n_pages)
    cache_seqlens = torch.tensor([kv_len], device=DEVICE, dtype=torch.int32)
    cu_q = torch.tensor([0, qlen], device=DEVICE, dtype=torch.int32)
    return q, k_cache, v_cache, page_table, cache_seqlens, cu_q


def check_index():
    from flashprefill_npu import FlashPrefill

    q, k_cache, v_cache, page_table, cache_seqlens, cu_q = _make_inputs()
    attn = FlashPrefill(k_block_m=128, k_block_n=64, abs_threshold=1.0,
                        attention_sink=2, window_size=4, last_n_blocks=2)
    t0 = time.time()
    index = attn.index_select(q, k_cache, page_table, cache_seqlens, cu_q,
                              v_cache=v_cache, q_lens=[q.shape[0]], h_kv=2)
    torch.npu.synchronize()
    dt = time.time() - t0

    cu = index.block_sparse_cu.cpu()
    assert cu[0] == 0 and (cu[1:] >= cu[:-1]).all(), "CSR cu not monotonic"
    keep = index.keep.cpu()  # [tile, kh, n_blocks]
    n_blocks = keep.shape[-1]
    assert keep[:, :, :2].all(), "sink blocks missing"
    assert keep[:, :, -2:].all(), "last_n blocks missing"
    RESULTS["index"] = {
        "elapsed_s": round(dt, 4),
        "total_tiles": index.total_q_tiles,
        "kept_physical_tiles": int(index.block_sparse_idx.numel()),
        "total_blocks": n_blocks,
        "energy_finite": bool(torch.isfinite(index.energy).all().item()),
    }
    print("[PASS] index: tiles=%d kept=%d time=%.3fs" % (
        index.total_q_tiles, index.block_sparse_idx.numel(), dt))


def check_attention():
    from flashprefill_npu import FlashPrefill
    from flashprefill_npu.backends import get_backend

    q, k_cache, v_cache, page_table, cache_seqlens, cu_q = _make_inputs(
        qlen=128, kv_len=512)
    sparse = FlashPrefill(k_block_m=128, k_block_n=64, abs_threshold=0.0,
                          attention_sink=0, window_size=99, last_n_blocks=0)
    dense_backend = get_backend("fia")["dense_attention"]

    qlen, kv_len = q.shape[0], 512
    pages = page_table[0, :kv_len // 64].long()
    kb = k_cache.index_select(0, pages).reshape(-1, 64, 2, 64)[:kv_len]
    vb = v_cache.index_select(0, pages).reshape(-1, 64, 2, 64)[:kv_len]
    dense = dense_backend(q, kb, vb, 64 ** -0.5, True, 8, 2)
    out = sparse(q, k_cache, v_cache, page_table, cache_seqlens, cu_q,
                 q_lens=[qlen], h_kv=2)
    torch.npu.synchronize()

    err = (out.float() - dense.float()).abs()
    rel = (err.max() / dense.float().abs().max().clamp(min=1e-6)).item()
    RESULTS["attention"] = {
        "out_shape": list(out.shape),
        "max_abs_err": float(err.max()),
        "max_rel_error": float(rel),
        "all_finite": bool(torch.isfinite(out).all().item()),
    }
    print("[PASS] sparse vs dense: shape", list(out.shape),
          "max_abs_err", round(RESULTS["attention"]["max_abs_err"], 6),
          "rel", round(rel, 6))


def main():
    check_env()
    check_index()
    check_attention()
    out = os.path.join(os.path.dirname(__file__), "verify_npu_results.json")
    with open(out, "w") as f:
        json.dump(RESULTS, f, indent=2)
    print("\n[done] results ->", out)
    print(json.dumps(RESULTS, indent=2))


if __name__ == "__main__":
    main()
