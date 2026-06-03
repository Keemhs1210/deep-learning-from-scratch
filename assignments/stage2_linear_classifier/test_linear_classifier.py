"""Stage 2 SGD 학습 루프 셀프테스트.

실행:  pytest assignments/stage2_linear_classifier -v
"""
import numpy as np

from linear_classifier import LinearSVM, Softmax


def _separable_blobs(seed=0):
    """2개 클래스가 또렷이 떨어진 toy 데이터. 선형 분류기가 잘 맞춰야 한다."""
    rng = np.random.default_rng(seed)
    n = 50
    a = rng.normal(loc=[-3, -3], scale=0.5, size=(n, 2))
    b = rng.normal(loc=[+3, +3], scale=0.5, size=(n, 2))
    X = np.vstack([a, b])
    y = np.array([0] * n + [1] * n)
    return X, y


def test_sgd_loss_decreases_svm():
    X, y = _separable_blobs()
    clf = LinearSVM()
    hist = clf.train(X, y, learning_rate=1e-2, reg=1e-4,
                     num_iters=200, batch_size=32, seed=0)
    assert len(hist) == 200
    # 후반 평균 loss가 초반보다 작아야 (학습이 진행됨)
    assert np.mean(hist[-20:]) < np.mean(hist[:20])


def test_sgd_softmax_learns_separable():
    X, y = _separable_blobs(1)
    clf = Softmax()
    clf.train(X, y, learning_rate=1e-1, reg=1e-5,
              num_iters=300, batch_size=32, seed=1)
    acc = np.mean(clf.predict(X) == y)
    assert acc > 0.95  # 또렷이 분리된 데이터면 거의 다 맞아야
