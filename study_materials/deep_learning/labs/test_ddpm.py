"""ddpm 셀프테스트. 확산 과정의 성질을 검증(정답 노출 없음).
실행: pytest study_materials/deep_learning/labs -v
"""
import numpy as np
import pytest

import ddpm


def _schedule(T=200):
    betas = ddpm.make_beta_schedule(T)
    alphas, alpha_bars = ddpm.make_alphas(betas)
    return betas, alphas, alpha_bars


def test_beta_schedule_in_range_and_increasing():
    betas = ddpm.make_beta_schedule(100, 1e-4, 0.02)
    assert betas.shape == (100,)
    assert betas[0] == pytest.approx(1e-4)
    assert betas[-1] == pytest.approx(0.02)
    assert np.all(np.diff(betas) >= 0)            # 단조 증가
    assert np.all((betas > 0) & (betas < 1))


def test_alpha_bars_monotone_decreasing_to_zero():
    betas, alphas, alpha_bars = _schedule(500)
    assert np.allclose(alphas, 1 - betas)
    assert np.all(np.diff(alpha_bars) <= 0)        # ᾱ_t 감소
    assert alpha_bars[0] < 1.0 and alpha_bars[0] > 0.99
    assert alpha_bars[-1] < 0.05                   # 거의 0 (순수 잡음)


def test_q_sample_formula():
    _, _, alpha_bars = _schedule(100)
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=(5, 3))
    noise = rng.normal(size=(5, 3))
    t = 40
    x_t = ddpm.q_sample(x0, t, alpha_bars, noise)
    ab = alpha_bars[t]
    expected = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * noise
    assert np.allclose(x_t, expected, atol=1e-10)


def test_q_sample_terminal_is_standard_normal():
    # 마지막 스텝에서 x_t 는 거의 N(0,1) (원본 정보 소실).
    betas, alphas, alpha_bars = _schedule(500)
    rng = np.random.default_rng(1)
    x0 = rng.normal(size=(2000, 1)) * 5 + 3        # 평균 3, 표준편차 5
    noise = rng.normal(size=(2000, 1))
    x_T = ddpm.q_sample(x0, len(betas) - 1, alpha_bars, noise)
    assert abs(x_T.mean()) < 0.2
    assert abs(x_T.std() - 1.0) < 0.15


def test_ddpm_loss():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(4, 3))
    assert ddpm.ddpm_loss(a, a) == pytest.approx(0.0)
    b = a + 1.0
    assert ddpm.ddpm_loss(a, b) == pytest.approx(1.0, abs=1e-9)


def test_p_sample_step_formula_and_deterministic_at_zero():
    betas, alphas, alpha_bars = _schedule(100)
    rng = np.random.default_rng(3)
    x_t = rng.normal(size=(4, 2))
    eps = rng.normal(size=(4, 2))
    z = rng.normal(size=(4, 2))
    # t == 0 이면 z 항이 빠져 결정적
    out0 = ddpm.p_sample_step(x_t, 0, eps, betas, alphas, alpha_bars, z)
    a_bar0 = alpha_bars[0]
    mean0 = (x_t - (betas[0] / np.sqrt(1 - a_bar0)) * eps) / np.sqrt(alphas[0])
    assert np.allclose(out0, mean0, atol=1e-10)
    # t > 0 이면 z 항 포함
    t = 50
    out = ddpm.p_sample_step(x_t, t, eps, betas, alphas, alpha_bars, z)
    a_bar = alpha_bars[t]
    mean = (x_t - (betas[t] / np.sqrt(1 - a_bar)) * eps) / np.sqrt(alphas[t])
    assert np.allclose(out, mean + np.sqrt(betas[t]) * z, atol=1e-10)


def test_sample_runs_and_returns_shape():
    betas, alphas, alpha_bars = _schedule(50)
    # 더미 ε 예측기(항상 0): 샘플러가 끝까지 도는지/유한값인지만 확인
    model_fn = lambda x, t: np.zeros_like(x)
    out = ddpm.sample(model_fn, (8, 2), betas, alphas, alpha_bars, seed=0)
    assert out.shape == (8, 2)
    assert np.all(np.isfinite(out))
