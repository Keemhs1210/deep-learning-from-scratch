"""Stage 1 셀프테스트. 정답을 노출하지 않고 성질만 검증한다.

실행:  pytest assignments/stage1_knn -v
"""
import numpy as np
import pytest

import knn
import data_utils as du


# ---------- 데이터 분할 ----------

def test_split_sizes_and_disjoint():
    X = np.arange(100 * 3).reshape(100, 3).astype(float)
    y = np.arange(100)
    Xtr, ytr, Xva, yva, Xte, yte = du.train_val_test_split(
        X, y, val_ratio=0.2, test_ratio=0.2, seed=42
    )
    # 크기 합 보존
    assert len(ytr) + len(yva) + len(yte) == 100
    assert len(yva) == 20 and len(yte) == 20 and len(ytr) == 60
    # 서로소: 레이블(=원래 인덱스)이 겹치지 않아야
    s = set(ytr.tolist()) | set(yva.tolist()) | set(yte.tolist())
    assert len(s) == 100


def test_split_keeps_pairing():
    # X[i] = i*[1,1,1] 이라 X 행과 y가 짝. 섞여도 짝이 유지돼야 한다.
    X = (np.arange(50)[:, None] * np.ones((1, 3))).astype(float)
    y = np.arange(50)
    Xtr, ytr, *_ = du.train_val_test_split(X, y, seed=1)
    for row, label in zip(Xtr, ytr):
        assert np.allclose(row, label)


def test_accuracy():
    assert du.accuracy(np.array([1, 2, 3]), np.array([1, 0, 3])) == pytest.approx(2 / 3)


# ---------- 거리 구현의 일치 ----------

def _toy():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(6, 4))
    X_train = rng.normal(size=(9, 4))
    return X, X_train


def test_three_distance_impls_agree():
    X, X_train = _toy()
    d2 = knn.compute_distances_two_loops(X, X_train)
    d1 = knn.compute_distances_one_loop(X, X_train)
    d0 = knn.compute_distances_no_loops(X, X_train)
    assert d2.shape == (6, 9)
    assert np.allclose(d2, d1, atol=1e-6)
    assert np.allclose(d2, d0, atol=1e-6)


def test_distance_matches_bruteforce():
    X, X_train = _toy()
    d = knn.compute_distances_no_loops(X, X_train)
    i, j = 2, 5
    expected = np.linalg.norm(X[i] - X_train[j])
    assert d[i, j] == pytest.approx(expected, abs=1e-6)


# ---------- 다수결 ----------

def test_predict_labels_k1():
    # 1-NN: 가장 가까운 이웃 레이블을 그대로.
    dists = np.array([[0.1, 5.0, 9.0],
                      [9.0, 0.2, 8.0]])
    y_train = np.array([0, 1, 2])
    pred = knn.predict_labels(dists, y_train, k=1)
    assert np.array_equal(pred, np.array([0, 1]))


def test_predict_labels_majority():
    # 3-NN 다수결: 가까운 3개 중 다수 클래스.
    dists = np.array([[1.0, 2.0, 3.0, 9.0]])
    y_train = np.array([5, 5, 7, 5])   # 가까운 3개: 5,5,7 → 5
    pred = knn.predict_labels(dists, y_train, k=3)
    assert pred[0] == 5


def test_predict_labels_tie_breaks_to_smaller_label():
    # 2-NN 동점: 레이블 {1, 3} 동수 → 더 작은 1 선택 규칙.
    dists = np.array([[1.0, 2.0]])
    y_train = np.array([3, 1])
    pred = knn.predict_labels(dists, y_train, k=2)
    assert pred[0] == 1


# ---------- end-to-end ----------

def test_knn_perfect_on_training_set_k1():
    # 학습셋 자신을 1-NN으로 예측하면 (중복 없으면) 100% 맞아야 한다.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 5))
    y = rng.integers(0, 3, size=20)
    clf = knn.KNearestNeighbor()
    clf.train(X, y)
    for mode in ("two_loops", "one_loop", "no_loops"):
        pred = clf.predict(X, k=1, mode=mode)
        assert np.array_equal(pred, y), f"mode={mode}"
