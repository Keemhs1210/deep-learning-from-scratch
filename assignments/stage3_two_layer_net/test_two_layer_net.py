"""Stage 3 셀프테스트. forward shape + 수치 gradient + 과적합 sanity.
정답 구현은 노출하지 않는다.

실행:  pytest assignments/stage3_two_layer_net -v
"""
import numpy as np
import pytest

from gradient_check import eval_numerical_gradient, rel_error
from two_layer_net import TwoLayerNet


def _net_and_data(seed=0):
    rng = np.random.default_rng(seed)
    D, H, C, N = 4, 10, 3, 7
    net = TwoLayerNet(D, H, C, weight_scale=0.1, seed=seed)
    X = rng.normal(size=(N, D))
    y = rng.integers(0, C, size=N)
    return net, X, y, C


def test_forward_scores_shape():
    net, X, y, C = _net_and_data()
    scores = net.loss(X)  # y 없음 → scores
    assert scores.shape == (X.shape[0], C)


def test_loss_is_scalar_and_finite():
    net, X, y, _ = _net_and_data(1)
    loss, grads = net.loss(X, y, reg=0.05)
    assert np.isscalar(loss) or np.ndim(loss) == 0
    assert np.isfinite(loss)
    for k in ("W1", "b1", "W2", "b2"):
        assert grads[k].shape == net.params[k].shape


@pytest.mark.parametrize("param", ["W1", "b1", "W2", "b2"])
def test_backward_matches_numerical_gradient(param):
    net, X, y, _ = _net_and_data(2)
    reg = 0.05
    _, grads = net.loss(X, y, reg=reg)

    def f(_):
        return net.loss(X, y, reg=reg)[0]

    num = eval_numerical_gradient(f, net.params[param])
    assert rel_error(grads[param], num) < 1e-5, f"{param} gradient mismatch"


def test_can_overfit_tiny_dataset():
    # 작은 데이터를 외우게 만들면 loss가 0 근처로. backward가 맞다는 강한 신호.
    rng = np.random.default_rng(3)
    D, H, C, N = 5, 50, 3, 10
    X = rng.normal(size=(N, D))
    y = rng.integers(0, C, size=N)
    net = TwoLayerNet(D, H, C, weight_scale=0.1, seed=3)
    hist = net.train(X, y, learning_rate=1e-1, reg=0.0,
                     num_iters=400, batch_size=N, seed=3)
    assert hist[-1] < 0.1                 # 거의 0
    assert np.mean(net.predict(X) == y) == 1.0  # 전부 암기
