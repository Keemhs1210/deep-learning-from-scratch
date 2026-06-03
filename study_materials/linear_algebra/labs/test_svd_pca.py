"""svd_pca 셀프테스트. np.linalg 정답지 + 성질 검증.
실행: pytest study_materials/linear_algebra/labs -v
"""
import numpy as np
import pytest

import svd_pca as sp


def test_pca_components_orthonormal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5))
    comp, mean = sp.pca_fit(X, k=3)
    assert comp.shape == (3, 5)
    assert mean.shape == (5,)
    assert np.allclose(comp @ comp.T, np.eye(3), atol=1e-8)


def test_pca_full_rank_reconstructs():
    # k = D 면 정보 손실 없이 복원돼야 한다.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 4))
    comp, mean = sp.pca_fit(X, k=4)
    Z = sp.pca_transform(X, comp, mean)
    X_rec = sp.pca_inverse(Z, comp, mean)
    assert np.allclose(X_rec, X, atol=1e-8)


def test_pca_captures_dominant_direction():
    # 분산이 한 방향에 몰린 데이터 → 1번 주축이 그 방향.
    rng = np.random.default_rng(2)
    t = rng.normal(size=(200, 1))
    direction = np.array([[3.0, 1.0]])
    X = t @ direction + 0.01 * rng.normal(size=(200, 2))
    comp, _ = sp.pca_fit(X, k=1)
    cos = abs(comp[0] @ direction[0] / (np.linalg.norm(comp[0]) * np.linalg.norm(direction[0])))
    assert cos > 0.999


def test_pseudo_inverse_matches_numpy():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(8, 3))
    assert np.allclose(sp.pseudo_inverse(A), np.linalg.pinv(A), atol=1e-8)


def test_pseudo_inverse_solves_lstsq():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(10, 3))
    x_true = np.array([1.0, 2.0, -1.0])
    b = A @ x_true
    x = sp.pseudo_inverse(A) @ b
    assert np.allclose(x, x_true, atol=1e-6)


def test_kabsch_recovers_known_rotation():
    rng = np.random.default_rng(5)
    P = rng.normal(size=(30, 3))
    # 알려진 회전(z축 90도)
    theta = np.pi / 2
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0],
                   [np.sin(theta),  np.cos(theta), 0],
                   [0, 0, 1.0]])
    Q = (Rz @ P.T).T
    R = sp.kabsch_rotation(P, Q)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-8)   # 직교
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)  # 회전(반사 아님)
    # 중심화 후 정합 확인
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    assert np.allclose((R @ Pc.T).T, Qc, atol=1e-6)
