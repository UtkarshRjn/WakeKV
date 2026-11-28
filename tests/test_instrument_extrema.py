"""Unit tests for Quest instrumentation helpers (no full HF model)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from wakekv.instrument import page_key_extrema, verify_query_key_attention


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
