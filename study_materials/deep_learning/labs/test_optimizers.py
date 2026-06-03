"""optimizers 셀프테스트. 작은 step 식 검증 + 볼록함수 수렴.
실행: pytest study_materials/deep_learning/labs -v
"""
import numpy as np
import pytest

import optimizers as opt


def test_sgd_one_step():
    w = np.array([1.0, 2.0])
    dw = np.array([0.5, -1.0])
    next_w, _ = opt.sgd(w, dw, {"learning_rate": 0.1})
    assert np.allclose(next_w, w - 0.1 * dw)


def test_momentum_accumulates():
    w = np.zeros(2)
    dw = np.array([1.0, 1.0])
    cfg = {"learning_rate": 0.1, "momentum": 0.9}
    w, cfg = opt.sgd_momentum(w, dw, cfg)
    # 두 번째 step 의 이동량이 첫 번째보다 커야(관성 누적)
    step1 = np.linalg.norm(cfg["velocity"])
    w, cfg = opt.sgd_momentum(w, dw, cfg)
    step2 = np.linalg.norm(cfg["velocity"])
    assert step2 > step1


def _minimize(update, w0, grad_fn, steps=500, config=None):
    w = w0.copy()
    cfg = dict(config or {})
    for _ in range(steps):
        w, cfg = update(w, grad_fn(w), cfg)
    return w


def test_all_optimizers_converge_on_quadratic():
    # f(w) = 0.5 * sum(a * w^2), 최소는 w=0. gradient = a*w.
    a = np.array([1.0, 5.0, 0.2])
    grad = lambda w: a * w
    w0 = np.array([3.0, -2.0, 4.0])
    for update, cfg in [
        (opt.sgd, {"learning_rate": 0.05}),
        (opt.sgd_momentum, {"learning_rate": 0.02, "momentum": 0.9}),
        (opt.rmsprop, {"learning_rate": 0.05}),
        (opt.adam, {"learning_rate": 0.1}),
    ]:
        w = _minimize(update, w0, grad, steps=800, config=cfg)
        assert np.linalg.norm(w) < 1e-2, f"{update.__name__} did not converge: {w}"


def test_adam_bias_correction_first_step():
    # 첫 step 에서 bias 보정이 있으면 이동폭이 대략 lr 규모여야(보정 없으면 ~lr*(1-b1)로 과소).
    w = np.zeros(1)
    dw = np.array([1.0])
    next_w, _ = opt.adam(w, dw, {"learning_rate": 0.1})
    move = abs(next_w[0] - w[0])
    assert move == pytest.approx(0.1, abs=2e-2)
