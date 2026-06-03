"""Lab — 최적화기 (개념: deep_learning/02_optimization_sgd_adam.md)

목표: SGD / 모멘텀 / RMSProp / Adam 업데이트를 직접 구현. NumPy만.
인터페이스는 CS231n optim.py 와 동일: next_w, config = update(w, dw, config).
config 에 상태(velocity, moment 등)를 담아 step 간 유지한다.
본문엔 길라잡이 + # TODO + raise NotImplementedError 만(공식은 개념 md 참조, 조립은 직접).
"""
from typing import Dict, Optional, Tuple

import numpy as np


def sgd(w: np.ndarray, dw: np.ndarray,
        config: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
    """순수 SGD: w ← w − lr·dw.

    Args:
        w:  파라미터, 임의 shape.
        dw: w 와 같은 shape 의 gradient.
        config: {'learning_rate': float}. None 이면 기본값 세팅.
    Returns:
        (next_w, config). next_w 는 w 와 같은 shape.
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-2)
    # ── 길라잡이 ──
    # next_w = w - lr * dw. (config['learning_rate'] 사용)
    # TODO
    raise NotImplementedError


def sgd_momentum(w: np.ndarray, dw: np.ndarray,
                 config: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
    """모멘텀 SGD. 과거 방향(velocity)을 누적해 진동을 줄이고 가속.

    상태: config['velocity'] (w 와 같은 shape, 0으로 시작).
    식(개념 md): v ← μ·v − lr·dw ;  w ← w + v.

    Args:
        w, dw: 파라미터와 gradient.
        config: {'learning_rate', 'momentum'(μ≈0.9), 'velocity'}.
    Returns:
        (next_w, config). config['velocity'] 갱신되어 유지.
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-2)
    config.setdefault("momentum", 0.9)
    v = config.get("velocity", np.zeros_like(w))
    # ── 길라잡이 ──
    # 1) v = momentum * v - lr * dw       # 관성 + 이번 기울기
    # 2) next_w = w + v
    # 3) config['velocity'] = v           # 다음 step 위해 저장 (이걸 빠뜨리면 모멘텀이 안 쌓인다)
    # TODO
    raise NotImplementedError


def rmsprop(w: np.ndarray, dw: np.ndarray,
            config: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
    """RMSProp. gradient 제곱의 이동평균으로 축별 보폭을 정규화.

    상태: config['cache'] (w 와 같은 shape).
    식: s ← ρ·s + (1−ρ)·dw² ;  w ← w − lr·dw/(√s+ε).

    Args:
        config: {'learning_rate', 'decay_rate'(ρ≈0.99), 'epsilon', 'cache'}.
    Returns:
        (next_w, config).
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-2)
    config.setdefault("decay_rate", 0.99)
    config.setdefault("epsilon", 1e-8)
    config.setdefault("cache", np.zeros_like(w))
    # ── 길라잡이 ──
    # 1) cache = decay_rate*cache + (1-decay_rate)*dw**2
    # 2) next_w = w - lr * dw / (np.sqrt(cache) + epsilon)
    # 3) config['cache'] = cache
    # TODO
    raise NotImplementedError


def adam(w: np.ndarray, dw: np.ndarray,
         config: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
    """Adam. 1차(방향)·2차(크기) 모멘트 + bias 보정.

    상태: config['m'], config['v'], config['t'].
    식(개념 md 참조):
        m ← β₁m + (1−β₁)dw ;  v ← β₂v + (1−β₂)dw²
        m̂ = m/(1−β₁ᵗ) ;  v̂ = v/(1−β₂ᵗ)        # t 는 step 카운터(1부터)
        w ← w − lr·m̂/(√v̂+ε)

    Args:
        config: {'learning_rate', 'beta1', 'beta2', 'epsilon', 'm', 'v', 't'}.
    Returns:
        (next_w, config). m, v, t 갱신 유지.
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-3)
    config.setdefault("beta1", 0.9)
    config.setdefault("beta2", 0.999)
    config.setdefault("epsilon", 1e-8)
    config.setdefault("m", np.zeros_like(w))
    config.setdefault("v", np.zeros_like(w))
    config.setdefault("t", 0)
    # ── 길라잡이 ──
    # 1) t += 1  (반드시 갱신 전에 증가. bias 보정의 지수로 쓰임)
    # 2) m = beta1*m + (1-beta1)*dw
    # 3) v = beta2*v + (1-beta2)*dw**2
    # 4) m_hat = m / (1 - beta1**t) ;  v_hat = v / (1 - beta2**t)   # 초기 0편향 제거
    # 5) next_w = w - lr * m_hat / (np.sqrt(v_hat) + epsilon)
    # 6) config 에 m, v, t 다시 저장.
    # 흔한 실수: bias 보정 생략 → 초반 스텝이 너무 작아짐. t 갱신 누락 → 보정 고정.
    # TODO
    raise NotImplementedError
