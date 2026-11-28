"""Unit tests for Quest instrumentation helpers (no GPU / HF model)."""

from __future__ import annotations

import numpy as np

from wakekv.instrument import page_key_extrema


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
