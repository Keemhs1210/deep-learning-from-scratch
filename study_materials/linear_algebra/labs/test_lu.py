"""lu 셀프테스트. np.linalg 를 정답지로 성질 검증.
실행: pytest study_materials/linear_algebra/labs -v
"""
import numpy as np
import pytest

import lu


def _rand_invertible(n, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    return A + n * np.eye(n)   # 대각 우세 → 가역·안정


def test_plu_reconstructs():
    A = _rand_invertible(5, 0)
    P, L, U = lu.plu_decompose(A)
    assert np.allclose(P @ A, L @ U, atol=1e-8)


def test_L_is_unit_lower_U_is_upper():
    A = _rand_invertible(6, 1)
    P, L, U = lu.plu_decompose(A)
    assert np.allclose(np.diag(L), 1.0)               # 대각 1
    assert np.allclose(L, np.tril(L))                 # 하삼각
    assert np.allclose(U, np.triu(U))                 # 상삼각


def test_P_is_permutation():
    A = _rand_invertible(5, 2)
    P, L, U = lu.plu_decompose(A)
    assert np.allclose(P.sum(axis=0), 1) and np.allclose(P.sum(axis=1), 1)
    assert np.allclose(np.sort(np.unique(P)), [0, 1])


def test_forward_back_substitution():
    rng = np.random.default_rng(3)
    n = 4
    L = np.tril(rng.normal(size=(n, n)), -1) + np.eye(n)
    U = np.triu(rng.normal(size=(n, n))) + n * np.eye(n)
    y_true = rng.normal(size=n)
    b = L @ y_true
    assert np.allclose(lu.forward_substitution(L, b), y_true, atol=1e-8)
    x_true = rng.normal(size=n)
    yy = U @ x_true
    assert np.allclose(lu.back_substitution(U, yy), x_true, atol=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_solve_matches_numpy(seed):
    A = _rand_invertible(5, seed)
    rng = np.random.default_rng(100 + seed)
    b = rng.normal(size=5)
    x = lu.solve(A, b)
    assert np.allclose(A @ x, b, atol=1e-8)
    assert np.allclose(x, np.linalg.solve(A, b), atol=1e-8)
