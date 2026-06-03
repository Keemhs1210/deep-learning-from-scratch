"""Lab — SVD 응용: PCA · 의사역행렬 · Kabsch 정합 (개념: linear_algebra/05_SVD.md)

목표: SVD 자체를 바닥부터 구현하는 건 어렵다(반복법). 대신 np.linalg.svd 를 '도구로 쓰는'
법을 익힌다 — PCA, pseudo-inverse, 점군 최적 회전. NumPy만.
본문엔 길라잡이 + # TODO + raise NotImplementedError 만(정답은 직접).
"""
from typing import Tuple

import numpy as np


def pca_fit(X: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """주성분 분석: 상위 k개 주축과 데이터 평균을 구한다.

    개념: 평균중심화한 X 의 SVD(X = U Σ Vᵀ)에서 V 의 앞 k열 = 분산이 큰 주축.
          (np.linalg.svd 가 Vᵀ 를 돌려줌에 주의.)

    Args:
        X: shape (N, D). N개 샘플, D차원.
        k: 남길 주성분 수 (k <= D).
    Returns:
        components: shape (k, D). 상위 k개 주축(행벡터, 정규직교).
        mean:       shape (D,). 열별 평균(투영/복원에 필요).
    """
    # ── 길라잡이 ──────────────────────────────────────────────────────────
    # 1) mean = X.mean(axis=0); Xc = X - mean        # 평균중심화 필수(안 하면 1번 주축이 평균방향)
    # 2) U, S, Vt = np.linalg.svd(Xc, full_matrices=False)   # Vt: (D, D), 행이 주축
    # 3) components = Vt[:k]                          # 상위 k개 주축 (k, D)
    # 검산: components @ components.T ≈ I_k (정규직교).
    # TODO
    raise NotImplementedError


def pca_transform(X: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """데이터를 주축 좌표로 투영(차원축소).

    Args:
        X: shape (N, D).
        components: shape (k, D).
        mean: shape (D,).
    Returns:
        Z: shape (N, k). 각 샘플의 주성분 좌표.
    """
    # ── 길라잡이 ──
    # 중심화 후 주축에 투영: (X - mean) @ components.T → (N, k). (선형대수: 기저로의 좌표 변환)
    # TODO
    raise NotImplementedError


def pca_inverse(Z: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """주성분 좌표에서 원공간으로 근사 복원.

    Args:
        Z: shape (N, k).
        components: shape (k, D).
        mean: shape (D,).
    Returns:
        X_approx: shape (N, D). k가 작을수록 손실 큼(압축).
    """
    # ── 길라잡이 ──
    # 투영의 역: Z @ components + mean → (N, D). (components 가 정규직교라 전치가 역방향)
    # TODO
    raise NotImplementedError


def pseudo_inverse(A: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    """SVD 기반 무어-펜로즈 의사역행렬 A⁺.

    개념: A = U Σ Vᵀ ⇒ A⁺ = V Σ⁺ Uᵀ. Σ⁺ 는 0 아닌 특이값의 역수(작은 값은 잘라 안정화).

    Args:
        A: shape (m, n) 임의.
        rcond: 최대 특이값 대비 이 비율보다 작은 특이값은 0으로 취급(잘라냄).
    Returns:
        A_pinv: shape (n, m). 최소제곱 해 x = A⁺ b 를 준다.
    """
    # ── 길라잡이 ──
    # 1) U, S, Vt = np.linalg.svd(A, full_matrices=False).  # S: (r,) 특이값 내림차순
    # 2) 임계값 tol = rcond * S[0]. S_inv = 1/S 단, S < tol 인 곳은 0 으로(나눗셈 폭발 방지).
    # 3) A_pinv = Vt.T @ diag(S_inv) @ U.T.  (diag 대신 브로드캐스팅: Vt.T * S_inv @ U.T 도 가능)
    # 검산: np.linalg.pinv 와 일치.
    # TODO
    raise NotImplementedError


def kabsch_rotation(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """두 점군 사이 최적 회전 R 찾기 (Kabsch / SVD). 자율주행 ICP 의 심장.

    개념: 중심화한 P, Q 의 교차공분산 H = Pᶜᵀ Qᶜ 의 SVD H=UΣVᵀ ⇒ R = V Uᵀ.
          반사(det=-1) 방지를 위해 V 의 마지막 열 부호를 보정한다.

    Args:
        P: shape (N, 3). 원본 점군.
        Q: shape (N, 3). 목표 점군(대응 순서 동일).
    Returns:
        R: shape (3, 3). P 를 Q 에 정렬하는 회전행렬(직교, det=+1). 즉 (R @ Pᶜᵀ).T ≈ Qᶜ.
    """
    # ── 길라잡이 ──────────────────────────────────────────────────────────
    # 1) 각 점군을 자기 중심으로 이동: Pc = P - P.mean(0), Qc = Q - Q.mean(0).
    # 2) 교차공분산 H = Pc.T @ Qc → (3,3).
    # 3) U, S, Vt = np.linalg.svd(H). R0 = Vt.T @ U.T.
    # 4) det 보정: d = sign(det(R0)). 만약 d<0 이면 Vt.T 의 마지막 열에 -1 을 곱해 다시 R 계산
    #    (반사를 회전으로 교정). 흔히 diag([1,1,d]) 를 끼워 R = Vt.T @ diag([1,1,d]) @ U.T.
    # 검산: RᵀR≈I, det(R)≈+1, 회전 적용 후 Qc 와 거의 일치.
    # TODO
    raise NotImplementedError
