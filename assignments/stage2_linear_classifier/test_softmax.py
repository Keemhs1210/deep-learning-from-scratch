"""Stage 2 Softmax 셀프테스트. 수치 gradient와 analytic gradient 일치 검증.
(정답 구현은 노출하지 않는다.)

실행:  pytest assignments/stage2_linear_classifier -v
"""
import numpy as np
import pytest

from gradient_check import eval_numerical_gradient, rel_error
from softmax import softmax_loss_naive, softmax_loss_vectorized


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    D, C, N = 6, 4, 10
    W = rng.normal(size=(D, C)) * 0.01
    X = rng.normal(size=(N, D))
    y = rng.integers(0, C, size=N)
    return W, X, y, C


def test_naive_matches_vectorized():
    W, X, y, _ = _toy()
    reg = 5e-2
    l1, dW1 = softmax_loss_naive(W, X, y, reg)
    l2, dW2 = softmax_loss_vectorized(W, X, y, reg)
    assert l1 == pytest.approx(l2, abs=1e-8)
    assert rel_error(dW1, dW2) < 1e-7


def test_softmax_gradient_numerical():
    W, X, y, _ = _toy(1)
    reg = 1e-1
    _, dW = softmax_loss_vectorized(W, X, y, reg)
    f = lambda w: softmax_loss_vectorized(w, X, y, reg)[0]
    dW_num = eval_numerical_gradient(f, W)
    assert rel_error(dW, dW_num) < 1e-6


def test_softmax_initial_loss_is_about_log_C():
    # W가 거의 0이면 모든 클래스 확률 ~ 1/C, loss ~ log(C). 구현 sanity check.
    W, X, y, C = _toy(2)
    W = W * 0.0  # 정확히 0
    loss, _ = softmax_loss_vectorized(W, X, y, 0.0)
    assert loss == pytest.approx(np.log(C), abs=1e-6)
