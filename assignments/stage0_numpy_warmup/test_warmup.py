"""Stage 0 셀프테스트. 정답 구현을 노출하지 않고 성질(property)만 검증한다.

실행:  pytest assignments/stage0_numpy_warmup -v
처음엔 전부 NotImplementedError로 실패한다. 채워가며 초록불로.
"""
import numpy as np
import pytest

import warmup as w


def test_relu_basic():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    out = w.relu(x)
    assert out.shape == x.shape
    assert np.all(out >= 0)
    # 음수는 0, 양수는 보존
    assert out[0] == 0 and out[2] == 0
    assert np.isclose(out[4], 2.0)


def test_sigmoid_range_and_symmetry():
    x = np.array([-50.0, -1.0, 0.0, 1.0, 50.0])
    out = w.sigmoid(x)
    assert out.shape == x.shape
    assert np.all((out > 0) & (out < 1))
    assert np.isclose(out[2], 0.5)               # sigmoid(0) = 0.5
    # 대칭성: sigmoid(-a) = 1 - sigmoid(a)
    assert np.isclose(out[1], 1 - out[3], atol=1e-6)
    assert np.all(np.isfinite(out))              # 큰 음수에서 overflow 없어야


def test_add_bias_column():
    X = np.arange(6.0).reshape(2, 3)
    out = w.add_bias_column(X)
    assert out.shape == (2, 4)
    assert np.allclose(out[:, -1], 1.0)          # 마지막 열은 전부 1
    assert np.allclose(out[:, :-1], X)           # 원본 보존


def test_standardize_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=5.0, scale=3.0, size=(100, 4))
    out = w.standardize(X)
    assert out.shape == X.shape
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(out.std(axis=0), 1.0, atol=1e-6)


def test_standardize_constant_column_no_nan():
    X = np.ones((5, 2))                          # std=0 인 열
    out = w.standardize(X)
    assert np.all(np.isfinite(out))              # 0으로 나눠 NaN/inf 나오면 실패


def test_one_hot():
    y = np.array([0, 2, 1, 2])
    out = w.one_hot(y, num_classes=3)
    assert out.shape == (4, 3)
    assert np.allclose(out.sum(axis=1), 1.0)     # 각 행 합 = 1
    assert out[1, 2] == 1 and out[3, 2] == 1
    assert out[0, 0] == 1 and out[2, 1] == 1


def test_softmax_rows_is_distribution():
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(7, 5))
    P = w.softmax_rows(scores)
    assert P.shape == scores.shape
    assert np.all(P > 0)
    assert np.allclose(P.sum(axis=1), 1.0)       # 각 행이 확률분포


def test_softmax_rows_numerically_stable():
    scores = np.array([[1000.0, 1001.0, 1002.0]])  # 그냥 exp 하면 overflow
    P = w.softmax_rows(scores)
    assert np.all(np.isfinite(P))
    assert np.allclose(P.sum(axis=1), 1.0)


def test_softmax_rows_shift_invariance():
    # softmax는 행에 상수를 더해도 결과 불변
    rng = np.random.default_rng(2)
    scores = rng.normal(size=(3, 4))
    a = w.softmax_rows(scores)
    b = w.softmax_rows(scores + 100.0)
    assert np.allclose(a, b, atol=1e-6)


def test_pairwise_sq_dist_matches_bruteforce():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(5, 3))
    B = rng.normal(size=(4, 3))
    D2 = w.pairwise_sq_dist(A, B)
    assert D2.shape == (5, 4)
    # 작은 입력은 명시적 루프로 정답을 만들어 비교 (검증용 brute force)
    expected = np.zeros((5, 4))
    for i in range(5):
        for j in range(4):
            diff = A[i] - B[j]
            expected[i, j] = np.dot(diff, diff)
    assert np.allclose(D2, expected, atol=1e-6)
    assert np.all(D2 >= 0)                        # clip 으로 음수 없어야


def test_pairwise_sq_dist_self_diagonal_zero():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(6, 3))
    D2 = w.pairwise_sq_dist(A, A)
    assert np.allclose(np.diag(D2), 0.0, atol=1e-6)  # 자기 자신과의 거리 0
