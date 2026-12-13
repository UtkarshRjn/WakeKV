"""Unit tests for Quest instrumentation helpers (no full HF model)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from wakekv.instrument import (
    CompactKeyExtrema,
    load_compact_key_extrema,
    lookup_page_extrema,
    page_key_extrema,
    verify_query_key_attention,
)


def test_page_key_extrema_per_page_minmax():
    # 5 tokens, page_size 2 → 3 pages; dims = 2
    keys = np.array(
        [
            [1.0, -1.0],
            [3.0, -3.0],
            [0.0, 0.0],
            [2.0, 4.0],
            [-5.0, 1.0],
        ],
        dtype=np.float32,
    )
    kmin, kmax = page_key_extrema(keys, page_size=2)
    assert kmin.shape == (3, 2)
    assert kmax.shape == (3, 2)
    np.testing.assert_allclose(kmin[0], [1.0, -3.0])
    np.testing.assert_allclose(kmax[0], [3.0, -1.0])
    np.testing.assert_allclose(kmin[1], [0.0, 0.0])
    np.testing.assert_allclose(kmax[1], [2.0, 4.0])
    np.testing.assert_allclose(kmin[2], [-5.0, 1.0])
    np.testing.assert_allclose(kmax[2], [-5.0, 1.0])


def test_growing_page_extrema_differ_from_final():
    """Prefix extrema on an incomplete page must not equal the final page."""
    page_size = 4
    keys = np.array(
        [
            [1.0, 0.0],
            [2.0, -1.0],
            [0.5, 3.0],
            [-2.0, 4.0],
        ],
        dtype=np.float32,
    )
    early, _ = page_key_extrema(keys[:2], page_size)  # 2 of 4 tokens
    final, _ = page_key_extrema(keys, page_size)
    assert early.shape[0] == 1 and final.shape[0] == 1
    assert not np.allclose(early[0], final[0])
    np.testing.assert_allclose(early[0], [1.0, -1.0])
    np.testing.assert_allclose(final[0], [-2.0, -1.0])


def test_verify_query_key_attention_accepts_matching_scores():
    rng = np.random.default_rng(0)
    n_q, n_kv, t, d = 4, 2, 8, 16
    q = torch.from_numpy(rng.standard_normal((n_q, d)).astype(np.float32))
    k = torch.from_numpy(rng.standard_normal((n_kv, t, d)).astype(np.float32))
    group = n_q // n_kv
    scale = 1.0 / math.sqrt(d)
    att = torch.zeros(n_q, t)
    for h in range(n_q):
        scores = torch.matmul(q[h], k[h // group].T) * scale
        att[h] = torch.softmax(scores, dim=-1)
    verify_query_key_attention(q, k, att, n_q, n_kv)


def test_verify_query_key_attention_rejects_unrotated_mismatch():
    rng = np.random.default_rng(1)
    n_q, n_kv, t, d = 2, 2, 5, 8
    q = torch.from_numpy(rng.standard_normal((n_q, d)).astype(np.float32))
    k = torch.from_numpy(rng.standard_normal((n_kv, t, d)).astype(np.float32))
    # Attention from a *different* query → must fail loudly.
    q_wrong = q + 1.0
    scale = 1.0 / math.sqrt(d)
    att = torch.zeros(n_q, t)
    for h in range(n_q):
        scores = torch.matmul(q[h], k[h].T) * scale
        att[h] = torch.softmax(scores, dim=-1)
    with pytest.raises(RuntimeError, match="does not match model attention"):
        verify_query_key_attention(q_wrong, k, att, n_q, n_kv)


class _FakePast:
    """Minimal past cache: key_cache[layer] = [B, n_kv, T, D]."""

    def __init__(self, keys: torch.Tensor):
        self.key_cache = [keys]


def test_compact_extrema_open_page_differs_until_complete(tmp_path: Path):
    """Growing-page extrema change; completed pages freeze."""
    page_size, d, n_kv = 4, 2, 1
    # 6 tokens → page0 complete (4), page1 open (2)
    keys = torch.tensor(
        [[[  # batch 0, kv 0
            [1.0, 0.0],
            [2.0, -1.0],
            [0.5, 3.0],
            [-2.0, 4.0],
            [10.0, 10.0],
            [0.0, -10.0],
        ]]],
        dtype=torch.float32,
    )
    past = _FakePast(keys)
    ext = CompactKeyExtrema.create(page_size, n_layers=1, n_kv_heads=n_kv, head_dim=d)
    ext.observe(past, ctx=6)
    assert ext.open_page[0] == 1
    assert 0 in ext.done_kmin[0][0]
    assert 1 not in ext.done_kmin[0][0]
    np.testing.assert_allclose(ext.done_kmin[0][0][0], [-2.0, -1.0])
    np.testing.assert_allclose(ext.open_kmin[0][0, 0], [0.0, -10.0])

    # Later tokens on page 1 must not rewrite page 0.
    keys2 = torch.cat(
        [keys, torch.tensor([[[[5.0, 5.0], [6.0, 6.0]]]], dtype=torch.float32)], dim=2
    )
    ext.observe(_FakePast(keys2), ctx=8)  # page1 now complete
    assert ext.open_page[1] == -1
    assert 1 in ext.done_kmin[0][0]
    np.testing.assert_allclose(ext.done_kmin[0][0][0], [-2.0, -1.0])  # unchanged

    out = tmp_path / "run"
    out.mkdir()
    ext.save(out)
    loaded = load_compact_key_extrema(out)
    assert loaded["layout"] == "completed_plus_open"
    # Step 0 open page lookup
    pair = lookup_page_extrema(loaded, t=0, layer=0, kv_head=0, page=1)
    assert pair is not None
    np.testing.assert_allclose(pair[0], [0.0, -10.0])
    # Completed page from done store
    pair0 = lookup_page_extrema(loaded, t=0, layer=0, kv_head=0, page=0)
    assert pair0 is not None
    np.testing.assert_allclose(pair0[0], [-2.0, -1.0])
