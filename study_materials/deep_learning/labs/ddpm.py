"""Lab — DDPM (확산 모델) 핵심 수학 (개념: deep_learning/05_diffusion.md)

스코프: 신경망(ε 예측기) 학습은 추상화하고, '확산 과정 자체'를 직접 구현한다 —
노이즈 스케줄, forward q_sample(닫힌형), 학습 타깃, reverse p_sample 한 스텝, 전체 샘플링 루프.
(CS231n A3 DDPM 노트북과 같은 관점: 모델은 주어지고 diffusion 과정을 채운다.)
NumPy만. 본문엔 길라잡이 + # TODO + raise NotImplementedError 만.

표기: T = 총 스텝, t = 0..T-1.  beta_t(노이즈량), alpha_t = 1-beta_t,
      alpha_bar_t = prod_{s<=t} alpha_s (ᾱ_t, 0..t 누적곱).
"""
from typing import Callable, Tuple

import numpy as np


def make_beta_schedule(T: int, beta_start: float = 1e-4,
                       beta_end: float = 0.02) -> np.ndarray:
    """선형 노이즈 스케줄 betas 생성.

    Args:
        T: 총 확산 스텝 수.
        beta_start, beta_end: 첫/마지막 스텝의 노이즈량(작게 시작해 크게).
    Returns:
        betas: shape (T,), beta_start..beta_end 등간격. 값은 (0,1).
    """
    # ── 길라잡이 ──
    # np.linspace(beta_start, beta_end, T). 끝. (스케줄 종류는 많지만 선형이 기본)
    # TODO
    raise NotImplementedError


def make_alphas(betas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """betas로부터 alphas와 alpha_bars(누적곱) 계산.

    Args:
        betas: shape (T,).
    Returns:
        alphas:     shape (T,), = 1 - betas.
        alpha_bars: shape (T,), = cumprod(alphas).  ᾱ_t. 단조 감소, ᾱ_0≈1, ᾱ_{T-1}≈0.
    """
    # ── 길라잡이 ──
    # alphas = 1 - betas ; alpha_bars = np.cumprod(alphas).
    # TODO
    raise NotImplementedError


def q_sample(x0: np.ndarray, t: int, alpha_bars: np.ndarray,
             noise: np.ndarray) -> np.ndarray:
    """Forward 확산: 깨끗한 x0를 스텝 t의 노이즈 낀 x_t로 (닫힌형, 한 방에).

    핵심 식(개념 md):  x_t = sqrt(ᾱ_t)·x0 + sqrt(1-ᾱ_t)·noise.
    → 어떤 t든 루프 없이 바로 만들 수 있다(학습 시 무작위 t를 뽑아 한 번에 노이즈 주입).

    Args:
        x0: shape (..., D). 원본 데이터(배치 가능).
        t: 스텝 인덱스 (0..T-1).
        alpha_bars: shape (T,). make_alphas의 출력.
        noise: x0와 같은 shape. ε ~ N(0, I) (검증을 위해 외부에서 주입).
    Returns:
        x_t: x0와 같은 shape.
    """
    # ── 길라잡이 ──
    # a_bar = alpha_bars[t]. x_t = sqrt(a_bar)*x0 + sqrt(1 - a_bar)*noise.
    # (브로드캐스팅: a_bar는 스칼라라 배치 전체에 적용됨.)
    # TODO
    raise NotImplementedError


def ddpm_loss(eps_pred: np.ndarray, eps_true: np.ndarray) -> float:
    """학습 손실: 주입한 노이즈를 네트워크가 맞히도록 하는 MSE.

    개념: DDPM의 학습 목표는 의외로 단순 — L = E‖ε − εθ(x_t, t)‖².
          (네트워크 εθ 자체는 이 lab 범위 밖. 여기선 손실 정의만.)

    Args:
        eps_pred: 예측 노이즈. shape (..., D).
        eps_true: 실제 주입 노이즈. 같은 shape.
    Returns:
        평균 제곱오차 (float).
    """
    # ── 길라잡이 ──
    # ((eps_pred - eps_true)**2).mean().
    # TODO
    raise NotImplementedError


def p_sample_step(x_t: np.ndarray, t: int, eps_pred: np.ndarray,
                  betas: np.ndarray, alphas: np.ndarray, alpha_bars: np.ndarray,
                  z: np.ndarray) -> np.ndarray:
    """Reverse 확산 한 스텝: x_t에서 노이즈를 한 겹 걷어 x_{t-1}로.

    핵심 식(개념 md):
        mean = (1/sqrt(alpha_t)) * ( x_t - (beta_t / sqrt(1-ᾱ_t)) * eps_pred )
        x_{t-1} = mean + sigma_t * z          (단, t == 0 이면 z 항 없음)
        sigma_t = sqrt(beta_t)                (간단한 분산 선택)

    Args:
        x_t: 현재 샘플. shape (..., D).
        t: 현재 스텝 (0..T-1).
        eps_pred: εθ(x_t, t) 예측 노이즈. x_t와 같은 shape.
        betas, alphas, alpha_bars: 스케줄. 각 shape (T,).
        z: 추가 잡음 ~ N(0,I). x_t와 같은 shape. (t==0이면 사용 안 함 — 결정적)
    Returns:
        x_{t-1}: x_t와 같은 shape.
    """
    # ── 길라잡이 ──
    # 1) beta_t = betas[t], alpha_t = alphas[t], a_bar = alpha_bars[t].
    # 2) coef = beta_t / sqrt(1 - a_bar).  mean = (x_t - coef*eps_pred) / sqrt(alpha_t).
    # 3) if t == 0: return mean   (마지막 스텝은 잡음 추가 안 함)
    #    else:      return mean + sqrt(beta_t) * z.
    # TODO
    raise NotImplementedError


def sample(model_fn: Callable[[np.ndarray, int], np.ndarray],
           shape: Tuple[int, ...],
           betas: np.ndarray, alphas: np.ndarray, alpha_bars: np.ndarray,
           seed: int = 0) -> np.ndarray:
    """순수 잡음에서 시작해 x_0까지 거슬러 생성(전체 reverse 루프).

    Args:
        model_fn: (x_t, t) -> eps_pred. ε 예측기(이 lab에선 외부에서 주입; 더미여도 됨).
        shape: 생성할 텐서 shape, 예: (batch, D).
        betas, alphas, alpha_bars: 스케줄. 각 (T,).
        seed: x_T와 각 스텝 z 샘플링 재현용.
    Returns:
        x0: shape == shape. 생성 결과.
    """
    # ── 길라잡이 ──
    # T = len(betas). rng = np.random.default_rng(seed).
    # x = rng.normal(size=shape)                      # x_T ~ N(0, I)
    # for t in range(T-1, -1, -1):                    # T-1 → 0 역순
    #     eps = model_fn(x, t)
    #     z = rng.normal(size=shape) if t > 0 else np.zeros(shape)
    #     x = p_sample_step(x, t, eps, betas, alphas, alpha_bars, z)
    # return x
    # TODO
    raise NotImplementedError
