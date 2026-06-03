"""Stage 2 SVM 셀프테스트. 수치 gradient로 analytic gradient를 검증한다.

실행:  pytest assignments/stage2_linear_classifier -v
"""
import numpy as np
import pytest

from gradient_check import eval_numerical_gradient, rel_error
from svm import svm_loss_naive, svm_loss_vectorized


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    D, C, N = 5, 3, 8
    W = rng.normal(size=(D, C)) * 0.01
    X = rng.normal(size=(N, D))
    y = rng.integers(0, C, size=N)
    return W, X, y


def test_naive_matches_vectorized():
    W, X, y = _toy()
    reg = 5e-2
    l1, dW1 = svm_loss_naive(W, X, y, reg)
    l2, dW2 = svm_loss_vectorized(W, X, y, reg)
    assert l1 == pytest.approx(l2, abs=1e-8)
    assert rel_error(dW1, dW2) < 1e-7


def test_svm_gradient_numerical_no_reg():
    W, X, y = _toy(1)
    reg = 0.0
    _, dW = svm_loss_vectorized(W, X, y, reg)
    f = lambda w: svm_loss_vectorized(w, X, y, reg)[0]
    dW_num = eval_numerical_gradient(f, W)
    # hinge는 꺾이는 점이 있어 약간 느슨하게
    assert rel_error(dW, dW_num) < 1e-5


def test_svm_gradient_numerical_with_reg():
    W, X, y = _toy(2)
    reg = 1e-1
    _, dW = svm_loss_vectorized(W, X, y, reg)
    f = lambda w: svm_loss_vectorized(w, X, y, reg)[0]
    dW_num = eval_numerical_gradient(f, W)
    assert rel_error(dW, dW_num) < 1e-5


def test_svm_loss_is_nonnegative():
    W, X, y = _toy(3)
    loss, _ = svm_loss_vectorized(W, X, y, 0.0)
    assert loss >= 0.0
