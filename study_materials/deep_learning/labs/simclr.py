"""Lab — SimCLR 대조 손실 NT-Xent / InfoNCE (개념: deep_learning/06_self_supervised.md)

스코프: SSL의 심장인 '대조 손실'을 NumPy로 직접. 네트워크 학습은 PyTorch 단계에서.
임베딩 배치가 [view1(0..N-1), view2(N..2N-1)] 로 쌓여 있고, 샘플 i의 positive는 (i+N)%(2N).
NumPy만. 본문엔 길라잡이 + # TODO + raise NotImplementedError 만.
"""
import numpy as np


def l2_normalize(Z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """행별 L2 정규화 (코사인 유사도의 전제).

    Args:
        Z: shape (M, D).
        eps: 0 division 방지.
    Returns:
        shape (M, D), 각 행 노름 ≈ 1.
    """
    # ── 길라잡이 ──
    # 행별 노름 = np.linalg.norm(Z, axis=1, keepdims=True). Z / (norm + eps).
    # TODO
    raise NotImplementedError


def similarity_matrix(z: np.ndarray, temperature: float) -> np.ndarray:
    """정규화된 임베딩의 코사인 유사도 행렬 / 온도.

    Args:
        z: shape (2N, D). (정규화 전이어도 내부에서 정규화)
        temperature: τ. 작을수록 분포가 날카로워짐.
    Returns:
        S: shape (2N, 2N). S[i,j] = (ẑᵢ·ẑⱼ)/τ. (선형대수: 정규화 후 z @ z.T = 모든 쌍 코사인)
    """
    # ── 길라잡이 ──
    # 1) zc = l2_normalize(z).
    # 2) S = zc @ zc.T / temperature.
    # TODO
    raise NotImplementedError


def positive_index(i: int, N: int) -> int:
    """샘플 i의 positive(같은 원본의 다른 뷰) 인덱스.

    배치가 [view1: 0..N-1, view2: N..2N-1] 일 때 짝은 (i+N) mod 2N.

    Args:
        i: anchor 인덱스 (0..2N-1).
        N: 원본 샘플 수(뷰는 2N개).
    Returns:
        positive 인덱스.
    """
    # ── 길라잡이 ──
    # (i + N) % (2 * N).
    # TODO
    raise NotImplementedError


def nt_xent_loss(z: np.ndarray, temperature: float = 0.5) -> float:
    """NT-Xent (normalized temperature-scaled cross-entropy) 대조 손실.

    개념 식(개념 md):
        L_i = − log [ exp(S[i, pos(i)]) / Σ_{k≠i} exp(S[i, k]) ]
        loss = mean_i L_i.
    즉 각 anchor i 에서, 자기 자신(self)은 분모에서 제외하고, positive 를 정답으로 하는
    cross-entropy. 분자=끌어당김(positive), 분모=밀어냄(negatives).

    Args:
        z: shape (2N, D). [view1; view2] 순서로 쌓인 임베딩(정규화 전 가능).
        temperature: τ.
    Returns:
        스칼라 손실 (float). 정렬된 pair일수록 작다.
    """
    # ── 길라잡이 ──────────────────────────────────────────────────────────
    # 1) M = z.shape[0]; N = M // 2.  S = similarity_matrix(z, temperature)  # (M, M)
    # 2) self 제외: 대각선을 매우 큰 음수로 만든다(softmax에서 ≈0 되도록).
    #    예: np.fill_diagonal(S, -1e9)  (또는 -inf). ← 이걸 빠뜨리면 self가 분모를 지배해 망가짐.
    # 3) 각 행 i에 대해 안정 log-softmax 를 구한다(행별 max 빼고 logsumexp).
    #    L_i = -(S[i, pos] - logsumexp(S[i, :])).  pos = positive_index(i, N).
    # 4) 모든 i에 대해 평균. (행 루프로 명확하게 짜도 좋다 — breakpoint 친화)
    # 흔한 실수: 정규화 누락, 대각 마스킹 누락, τ로 나누기 누락.
    # TODO
    raise NotImplementedError
