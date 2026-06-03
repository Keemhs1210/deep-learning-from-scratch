"""attention 셀프테스트. shape·확률성질·mask·가중평균 검증.
실행: pytest study_materials/deep_learning/labs -v
"""
import numpy as np
import pytest

import attention as at


def test_softmax_lastdim():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 4, 5))
    p = at.softmax_lastdim(x)
    assert p.shape == x.shape
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.all(p > 0)


def test_attention_shapes_and_weights():
    rng = np.random.default_rng(1)
    Q = rng.normal(size=(4, 8))
    K = rng.normal(size=(6, 8))
    V = rng.normal(size=(6, 3))
    out, w = at.scaled_dot_product_attention(Q, K, V)
    assert out.shape == (4, 3)
    assert w.shape == (4, 6)
    assert np.allclose(w.sum(axis=1), 1.0)   # 각 query 의 가중치 합 1


def test_attention_is_convex_combination_of_values():
    # 출력은 V 행들의 가중평균 → 각 출력 좌표는 V 그 좌표의 [min, max] 안.
    rng = np.random.default_rng(2)
    Q = rng.normal(size=(5, 4))
    K = rng.normal(size=(7, 4))
    V = rng.normal(size=(7, 2))
    out, _ = at.scaled_dot_product_attention(Q, K, V)
    assert np.all(out <= V.max(axis=0) + 1e-6)
    assert np.all(out >= V.min(axis=0) - 1e-6)


def test_causal_mask_blocks_future():
    mask = at.causal_mask(4)
    assert mask.shape == (4, 4)
    assert mask[0, 1] and mask[0, 3]      # 미래는 가림
    assert not mask[1, 0] and not mask[2, 2]  # 과거·자기 자신은 봄


def test_causal_attention_ignores_future():
    rng = np.random.default_rng(3)
    n, d = 5, 6
    Q = rng.normal(size=(n, d))
    K = rng.normal(size=(n, d))
    V = rng.normal(size=(n, 2))
    mask = at.causal_mask(n)
    _, w = at.scaled_dot_product_attention(Q, K, V, mask=mask)
    # 미래(상삼각) 가중치는 ~0 이어야
    upper = np.triu(np.ones((n, n), bool), k=1)
    assert np.allclose(w[upper], 0.0, atol=1e-6)
    # 첫 토큰은 자기 자신만 봄 → 가중치 1
    assert w[0, 0] == pytest.approx(1.0, abs=1e-6)
