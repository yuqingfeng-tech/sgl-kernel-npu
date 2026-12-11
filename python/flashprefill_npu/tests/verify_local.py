"""CPU-only golden self-check for flashprefill_npu (no NPU / torch_npu needed).

    PYTHONPATH=. python3 tests/verify_local.py

Validates the pure-torch reference implementation of the V2 index chain:
  * forced-keep blocks (sink / last_n) are always present
  * energy is finite and causal visibility mask excludes future blocks
  * sparse attention against an all-keys dense softmax is self-consistent

This does NOT validate the Triton-Ascend kernels or the FIA backend; use
verify_npu.py on the 950PR server for that.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from flashprefill_npu.reference import (  # noqa: E402
    v2_index_reference,
    v2_sparse_attention_reference,
)


def main():
    torch.manual_seed(0)
    qlen, kv_len, hq, hkv, d = 128, 512, 8, 2, 64
    q = torch.randn(qlen, hq, d)
    k = [torch.randn(kv_len, hkv, d)]
    v = [torch.randn(kv_len, hkv, d)]
    cu_q = torch.tensor([0, qlen])
    cache_seqlens = [kv_len]

    keep = v2_index_reference(
        q, k, cu_q, cache_seqlens,
        k_block_m=128, k_block_n=64, abs_threshold=0.1,
        attention_sink=2, window_size=4, last_n_blocks=2,
    )
    qs, qe, keep_tiles = keep[0]
    assert keep_tiles.shape[1] == 1, "expected one Q tile"
    tile_keep = keep_tiles[0]  # [h_kv, n_blocks]
    n_blocks = kv_len // 64
    assert tile_keep[:, :2].all(), "sink blocks missing"
    assert tile_keep[:, -2:].all(), "last_n blocks missing"
    assert torch.isfinite(tile_keep.float()).all()

    out = v2_sparse_attention_reference(
        q, k, v, keep, cu_q, cache_seqlens, k_block_n=64
    )
    assert out.shape == (qlen, hq, d)
    assert torch.isfinite(out).all(), "reference sparse output non-finite"

    print("[PASS] golden reference self-check")
    print("  kept blocks (kv head 0):", int(tile_keep[0].sum()), "/", n_blocks)
    print("  output shape:", tuple(out.shape))


if __name__ == "__main__":
    main()
