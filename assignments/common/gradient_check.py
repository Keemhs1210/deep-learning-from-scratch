"""수치 미분 기반 gradient 검증 유틸 (테스트 인프라).

이 파일은 '정답'이 아니라 '채점 도구'다. 네가 구현한 analytic gradient가
수치 gradient(유한 차분)와 일치하는지 비교하는 데 쓴다. CS231n에서 학생에게
제공되는 도구와 동일한 역할이며, 과제의 답을 노출하지 않는다.

수치 gradient의 핵심 아이디어 (C++ 직관):
    f(x)의 i번째 입력에 대한 편미분은 중앙 차분으로 근사한다.
        df/dx_i ≈ (f(x + h*e_i) - f(x - h*e_i)) / (2h)
    각 차원을 하나씩 흔들어 보며 출력 변화를 측정하는 '브루트포스 미분'이다.
    느리지만 backprop 구현의 정답지 역할을 한다.
"""
import numpy as np


def rel_error(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """두 배열의 상대 오차(relative error) 최댓값.

    Args:
        a, b: 같은 shape의 배열 (analytic vs numeric gradient 등)
        eps:  0으로 나누기 방지용 작은 값
    Returns:
        max |a-b| / max(eps, |a|+|b|).  보통 1e-7 이하면 일치로 본다.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b) / np.maximum(eps, np.abs(a) + np.abs(b))))


def eval_numerical_gradient(f, x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """스칼라 함수 f: R^n -> R 의 x에서의 수치 gradient.

    Args:
        f: numpy 배열을 받아 스칼라(float)를 반환하는 함수
        x: gradient를 구할 지점. shape 임의. (in-place로 잠깐 흔들었다 되돌린다)
        h: 유한 차분 폭
    Returns:
        grad: x와 같은 shape. f의 x에 대한 수치 gradient.
    """
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]

        x[idx] = old + h
        fxph = f(x)
        x[idx] = old - h
        fxmh = f(x)
        x[idx] = old  # 원복

        grad[idx] = (fxph - fxmh) / (2.0 * h)
        it.iternext()
    return grad


def eval_numerical_gradient_array(f, x: np.ndarray, df: np.ndarray,
                                  h: float = 1e-5) -> np.ndarray:
    """벡터 출력 함수 f: R^n -> R^m 의 (upstream df에 대한) 수치 gradient.

    layer의 backward를 검증할 때 쓴다. upstream gradient df가 주어졌을 때,
        dx = d(sum(f(x) * df)) / dx
    를 수치적으로 계산한다 (vector-Jacobian product).

    Args:
        f:  numpy 배열을 받아 같은 의미의 출력 배열을 반환하는 함수
        x:  입력. backward의 dx와 같은 shape
        df: upstream gradient. f(x)와 같은 shape
        h:  유한 차분 폭
    Returns:
        grad: x와 같은 shape의 수치 gradient.
    """
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]

        x[idx] = old + h
        pos = f(x).copy()
        x[idx] = old - h
        neg = f(x).copy()
        x[idx] = old

        grad[idx] = np.sum((pos - neg) * df) / (2.0 * h)
        it.iternext()
    return grad
