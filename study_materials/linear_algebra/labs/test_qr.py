"""qr 셀프테스트. np.linalg 를 정답지로 성질 검증(부호 자유도는 성질로 우회).
실행: pytest study_materials/linear_algebra/labs -v
"""
import numpy as np
import pytest

import qr


def test_qr_reconstructs():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 4))
    Q, R = qr.qr_gram_schmidt(A)
    assert Q.shape == (6, 4) and R.shape == (4, 4)
    assert np.allclose(Q @ R, A, atol=1e-8)


def test_Q_orthonormal_R_upper():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(7, 5))
    Q, R = qr.qr_gram_schmidt(A)
    assert np.allclose(Q.T @ Q, np.eye(5), atol=1e-8)   # 정규직교
    assert np.allclose(R, np.triu(R), atol=1e-10)        # 상삼각


def test_lstsq_matches_numpy():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(20, 3))
    x_true = np.array([1.0, -2.0, 0.5])
    b = A @ x_true + 0.01 * rng.normal(size=20)   # 약한 노이즈
    x = qr.solve_lstsq(A, b)
    x_np, *_ = np.linalg.lstsq(A, b, rcond=None)
    assert np.allclose(x, x_np, atol=1e-6)
    # 잔차가 진짜 최소인지: 정답 근처여야
    assert np.allclose(x, x_true, atol=0.1)


def test_lstsq_normal_equation_consistency():
    # 최소제곱 해는 정규방정식 AᵀA x = Aᵀb 를 만족해야 한다.
    rng = np.random.default_rng(3)
    A = rng.normal(size=(15, 4))
    b = rng.normal(size=15)
    x = qr.solve_lstsq(A, b)
    assert np.allclose(A.T @ A @ x, A.T @ b, atol=1e-6)
