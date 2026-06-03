"""Lab — QR 분해와 최소제곱 (개념: linear_algebra/04_QR_decomposition.md)

목표: Modified Gram-Schmidt 로 A=QR 을 직접 구하고, 그걸로 과결정 최소제곱을 푼다.
NumPy만(np.linalg.qr/lstsq 금지 — 검증에서만 정답지로 사용).
본문엔 길라잡이 + # TODO + raise NotImplementedError 만.
"""
from typing import Tuple

import numpy as np


def qr_gram_schmidt(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """축소형 QR 분해 (Modified Gram-Schmidt).

    개념: A 의 열들을 차례로 직교화 → 정규직교 기저 Q, 표현 계수 R(상삼각).
          고전 GS 보다 수치 안정한 'modified' 버전을 쓴다(잔차를 즉시 갱신).

    Args:
        A: shape (m, n), m >= n, 열들이 선형독립 가정.
    Returns:
        Q: shape (m, n), 열이 정규직교 (QᵀQ ≈ I_n).
        R: shape (n, n), 상삼각.
        Q @ R ≈ A.
    """
    # ── 길라잡이 ──────────────────────────────────────────────────────────
    # m, n = A.shape. Q = np.zeros((m, n)), R = np.zeros((n, n)). V = A.copy().astype(float)
    # for i in range(n):                      # i번째 직교 기저 만들기
    #   R[i, i] = norm(V[:, i])               # 현재 i열의 길이
    #   Q[:, i] = V[:, i] / R[i, i]           # 정규화 → i번째 단위 기저
    #   for j in range(i+1, n):               # 남은 열들에서 q_i 성분 제거(modified: 즉시 갱신)
    #       R[i, j] = Q[:, i] @ V[:, j]        # q_i 방향 성분
    #       V[:, j] -= R[i, j] * Q[:, i]       # 그 성분을 빼서 q_i 와 직교화
    # 검산: Q@R≈A, Qᵀ@Q≈I, R 상삼각. (R[i,i] 가 0 이면 열이 종속 — 가정 위반)
    # TODO
    raise NotImplementedError


def solve_lstsq(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """과결정 최소제곱 min‖Ax−b‖ 를 QR 로 푼다.

    개념: A=QR ⇒ Rx = Qᵀb (R 상삼각이라 후진대입). 정규방정식보다 수치 안정.

    Args:
        A: shape (m, n), m >= n.
        b: shape (m,).
    Returns:
        x: shape (n,). 잔차 ‖Ax−b‖ 를 최소화.
    """
    # ── 길라잡이 ──
    # 1) Q, R = qr_gram_schmidt(A).
    # 2) rhs = Q.T @ b → (n,).
    # 3) Rx = rhs 를 후진대입으로 푼다(상삼각). lu.back_substitution 을 재사용하거나 직접.
    # TODO
    raise NotImplementedError
