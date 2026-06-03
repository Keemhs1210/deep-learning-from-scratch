"""Lab — 벡터 기본 연산 (개념: linear_algebra/01_scalars_vectors.md)

목표: 노름/정규화/코사인 유사도/외적/투영을 루프 없이 NumPy로. NumPy만 사용.
본문에는 길라잡이 주석 + # TODO + raise NotImplementedError 만 둔다(정답은 직접).
검증: pytest study_materials/linear_algebra/labs
"""
import numpy as np


def l2_norm(v: np.ndarray) -> float:
    """벡터의 L2 노름(길이) ‖v‖ = sqrt(v·v).

    Args:
        v: shape (D,).
    Returns:
        float 길이.
    """
    # ── 길라잡이 ──
    # 내적 v·v 는 (v**2).sum() 또는 v @ v. 거기에 sqrt. (np.linalg.norm 을 쓰지 말고 직접)
    # TODO
    raise NotImplementedError


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """단위벡터로 정규화 v/‖v‖ (방향만 남김).

    Args:
        v: shape (D,).
        eps: 0 벡터 나눗셈 방지.
    Returns:
        shape (D,), 노름 ≈ 1 (단, 입력이 0이면 0 근처).
    """
    # ── 길라잡이 ──
    # l2_norm 으로 길이를 구해 나눈다. 분모에 eps 를 더해 0 division 방지.
    # TODO
    raise NotImplementedError


def cosine_similarity_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """두 집합의 모든 쌍 코사인 유사도 — 루프 없이.

    cos(aᵢ, bⱼ) = (aᵢ·bⱼ)/(‖aᵢ‖‖bⱼ‖).

    Args:
        A: shape (M, D).
        B: shape (N, D).
    Returns:
        S: shape (M, N). S[i,j] = aᵢ 와 bⱼ 의 코사인 유사도.  값 범위 [-1, 1].
    """
    # ── 길라잡이 ──
    # 1) A, B 의 각 행을 단위벡터로 정규화한다(행별 노름으로 나눔, keepdims!).
    # 2) 정규화된 행끼리 내적 = A_unit @ B_unit.T → (M, N). (선형대수: 행렬곱 = 모든 쌍 내적)
    # TODO
    raise NotImplementedError


def outer_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """외적 a ⊗ b = a bᵀ (rank-1 행렬).

    개념: gradient 누적·공분산 업데이트의 단위. (linear_algebra_intuition 패턴 4)

    Args:
        a: shape (M,).
        b: shape (N,).
    Returns:
        shape (M, N). out[i,j] = a[i] * b[j].
    """
    # ── 길라잡이 ──
    # (M,1) 과 (1,N) 의 브로드캐스팅 곱, 또는 np.outer. a[:,None]*b[None,:] 형태.
    # TODO
    raise NotImplementedError


def project(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a 를 b 방향으로 투영한 벡터 proj_b(a) = ((a·b)/(b·b)) b.

    개념: a 중 b 방향 성분만 남김. Gram-Schmidt(QR)의 빌딩블록.

    Args:
        a, b: shape (D,).
    Returns:
        shape (D,), b 와 평행한 벡터.
    """
    # ── 길라잡이 ──
    # 스칼라 계수 (a·b)/(b·b) 를 구해 b 에 곱한다. b 가 단위벡터면 계수는 a·b.
    # TODO
    raise NotImplementedError
