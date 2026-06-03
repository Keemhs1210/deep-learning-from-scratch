"""simclr 셀프테스트. NT-Xent 손실의 성질 검증(정답 노출 없음).
실행: pytest study_materials/deep_learning/labs -v
"""
import numpy as np
import pytest

import simclr


def test_l2_normalize_unit_rows():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(6, 4))
    Zn = simclr.l2_normalize(Z)
    assert np.allclose(np.linalg.norm(Zn, axis=1), 1.0, atol=1e-9)


def test_positive_index():
    N = 4
    assert simclr.positive_index(0, N) == 4
    assert simclr.positive_index(4, N) == 0
    assert simclr.positive_index(2, N) == 6
    assert simclr.positive_index(7, N) == 3


def test_similarity_matrix_shape_and_diag():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(8, 5))
    S = simclr.similarity_matrix(z, temperature=0.5)
    assert S.shape == (8, 8)
    # 정규화된 자기 자신과의 유사도 = 1/τ
    assert np.allclose(np.diag(S), 1.0 / 0.5, atol=1e-6)


def test_loss_positive():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(10, 6))
    loss = simclr.nt_xent_loss(z, temperature=0.5)
    assert loss > 0 and np.isfinite(loss)


def test_aligned_pairs_have_low_loss_matching_formula():
    # 원본 N개를 서로 직교(정규직교)로, view2 = view1 (완벽 정렬).
    # 그러면 positive 유사도 = 1/τ, negative 유사도 = 0.
    # 이론적 손실 = -log( e^{1/τ} / (e^{1/τ} + (2N-2)) ).
    N, tau = 4, 0.5
    E = np.eye(N)                 # N개 정규직교 (D=N)
    z = np.vstack([E, E])         # (2N, N), view2=view1
    loss = simclr.nt_xent_loss(z, temperature=tau)
    pos = np.exp(1.0 / tau)
    expected = -np.log(pos / (pos + (2 * N - 2)))
    assert loss == pytest.approx(expected, abs=1e-6)


def test_aligned_better_than_random():
    rng = np.random.default_rng(3)
    N = 8
    E = rng.normal(size=(N, 16))
    aligned = np.vstack([E, E])               # 완벽 정렬
    random_z = rng.normal(size=(2 * N, 16))   # 무작위
    assert simclr.nt_xent_loss(aligned, 0.5) < simclr.nt_xent_loss(random_z, 0.5)


def test_self_excluded_from_denominator():
    # self가 분모에 포함되면 정렬 손실이 위 공식과 안 맞는다 → 위 formula 테스트가 사실상 검증.
    # 추가로: 손실이 self 유사도(가장 큰 값)에 지배되지 않는지 간접 확인.
    N, tau = 3, 0.5
    E = np.eye(N)
    z = np.vstack([E, E])
    loss = simclr.nt_xent_loss(z, tau)
    pos = np.exp(1.0 / tau)
    wrong_if_self_included = -np.log(pos / (pos + pos + (2 * N - 2)))  # self도 분모에 든 경우
    assert abs(loss - wrong_if_self_included) > 1e-3   # self가 제외됐어야 다른 값
