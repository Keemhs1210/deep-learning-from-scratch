"""Lab — LU 분해와 선형계 풀이 (개념: linear_algebra/03_LU_decomposition.md)

목표: 부분 피벗 LU(PA=LU)와 전진/후진 대입으로 Ax=b 를 직접 푼다. NumPy만(np.linalg.solve/lu 금지).
검증은 np.linalg 를 정답지로. 본문엔 길라잡이 + # TODO + raise NotImplementedError 만.
"""
from typing import Tuple

import numpy as np


def plu_decompose(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """부분 피벗 LU 분해: PA = LU.

    개념: 가우스 소거를 기록. 소거에 쓴 배수 → L(하삼각, 대각 1), 소거 결과 → U(상삼각),
          행 교환 → P(순열행렬). 대각에 가장 큰 값을 올려 수치 안정.

    Args:
        A: shape (n, n), 정사각·가역 가정.
    Returns:
        P: shape (n, n) 순열행렬(각 행/열에 1 하나).
        L: shape (n, n) 하삼각, 대각 1.
        U: shape (n, n) 상삼각.
        세 행렬은 P @ A ≈ L @ U 를 만족.
    """
    # ── 길라잡이 ──────────────────────────────────────────────────────────
    # 1) U = A.copy().astype(float), L = np.eye(n), P = np.eye(n). (n = A.shape[0])
    # 2) for k in range(n):                       # k = 현재 피벗 열
    #      a) 부분 피벗: U[k:, k] 에서 |값| 이 최대인 행 p 를 찾는다(np.argmax(np.abs(...)) + k).
    #         p != k 면 U 의 k행↔p행 교환, P 도 같은 교환, L 의 '이미 채운 왼쪽 부분(:k)'도 교환.
    #      b) for i in range(k+1, n):             # 아래 행들 소거
    #            factor = U[i, k] / U[k, k]        # 이 배수가 곧 L[i, k]
    #            L[i, k] = factor
    #            U[i, k:] -= factor * U[k, k:]     # i행에서 k행의 factor배를 뺀다
    # 3) 검산: P @ A 와 L @ U 가 np.allclose. (피벗 교환을 L 에도 반영했는지 주의 — 흔한 버그)
    # TODO
    raise NotImplementedError


def forward_substitution(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """하삼각 Ly=b 를 전진대입으로 푼다.

    Args:
        L: shape (n, n) 하삼각(대각 1 가정).
        b: shape (n,).
    Returns:
        y: shape (n,).
    """
    # ── 길라잡이 ──
    # 위에서부터: y[i] = b[i] - sum_{j<i} L[i,j]*y[j].  (이미 구한 y[:i] 와 L[i,:i] 의 내적을 뺀다)
    # TODO
    raise NotImplementedError


def back_substitution(U: np.ndarray, y: np.ndarray) -> np.ndarray:
    """상삼각 Ux=y 를 후진대입으로 푼다.

    Args:
        U: shape (n, n) 상삼각.
        y: shape (n,).
    Returns:
        x: shape (n,).
    """
    # ── 길라잡이 ──
    # 아래서부터: x[i] = (y[i] - sum_{j>i} U[i,j]*x[j]) / U[i,i].  대각으로 나누는 것 잊지 마라.
    # TODO
    raise NotImplementedError


def solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ax=b 를 PLU + 전진/후진 대입으로 푼다.

    Args:
        A: shape (n, n) 가역.
        b: shape (n,).
    Returns:
        x: shape (n,).  A @ x ≈ b.
    """
    # ── 길라잡이 ──
    # 1) P, L, U = plu_decompose(A).
    # 2) PA=LU 이므로 Ax=b ⇔ LUx = Pb. 먼저 pb = P @ b.
    # 3) Ly = pb (전진) → Ux = y (후진).
    # TODO
    raise NotImplementedError
