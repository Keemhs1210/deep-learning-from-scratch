"""vector_ops 셀프테스트. np.linalg 를 정답지로 비교(성질 검증, 답은 노출 안 함).
실행: pytest study_materials/linear_algebra/labs -v
"""
import numpy as np
import pytest

import vector_ops as vo


def test_l2_norm():
    v = np.array([3.0, 4.0])
    assert vo.l2_norm(v) == pytest.approx(5.0)
    rng = np.random.default_rng(0)
    u = rng.normal(size=7)
    assert vo.l2_norm(u) == pytest.approx(np.linalg.norm(u))


def test_normalize_unit_length():
    rng = np.random.default_rng(1)
    v = rng.normal(size=5)
    u = vo.normalize(v)
    assert np.linalg.norm(u) == pytest.approx(1.0, abs=1e-9)
    # 방향 보존(평행)
    assert np.allclose(u * np.linalg.norm(v), v, atol=1e-9)


def test_normalize_zero_safe():
    z = np.zeros(4)
    out = vo.normalize(z)
    assert np.all(np.isfinite(out))


def test_cosine_similarity_matrix():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(5, 4))
    S = vo.cosine_similarity_matrix(A, B)
    assert S.shape == (3, 5)
    assert np.all(S <= 1 + 1e-6) and np.all(S >= -1 - 1e-6)
    # brute force 한 쌍 검증
    i, j = 1, 3
    expected = (A[i] @ B[j]) / (np.linalg.norm(A[i]) * np.linalg.norm(B[j]))
    assert S[i, j] == pytest.approx(expected, abs=1e-6)


def test_cosine_self_is_one():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(4, 6))
    S = vo.cosine_similarity_matrix(A, A)
    assert np.allclose(np.diag(S), 1.0, atol=1e-6)


def test_outer_product():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, -1.0])
    out = vo.outer_product(a, b)
    assert out.shape == (3, 2)
    assert np.allclose(out, np.outer(a, b))
    # rank-1 이어야
    assert np.linalg.matrix_rank(out) == 1


def test_project():
    a = np.array([2.0, 3.0])
    b = np.array([1.0, 0.0])     # x축
    p = vo.project(a, b)
    assert np.allclose(p, [2.0, 0.0])   # x성분만
    # 잔차 (a-p) 는 b 와 직교해야
    assert (a - p) @ b == pytest.approx(0.0, abs=1e-9)
