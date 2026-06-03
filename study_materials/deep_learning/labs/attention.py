"""Lab — scaled dot-product attention (개념: deep_learning/04_transformer.md)

목표: Transformer 의 핵심 연산을 루프 없이 행렬곱으로. NumPy만.
(multi-head/블록은 assignments/stage7 에서. 여기선 단일 attention 의 본질만.)
본문엔 길라잡이 + # TODO + raise NotImplementedError 만.
"""
from typing import Optional, Tuple

import numpy as np


def softmax_lastdim(x: np.ndarray) -> np.ndarray:
    """마지막 축에 대한 수치 안정 softmax.

    Args:
        x: shape (..., K). 임의 선행 차원 + 마지막 축 K.
    Returns:
        같은 shape, 마지막 축이 확률분포(합 1).
    """
    # ── 길라잡이 ──
    # 마지막 축 기준 max 를 빼고(keepdims) exp → 마지막 축 합으로 나눈다. (Stage 0 softmax_rows 의 일반화)
    # TODO
    raise NotImplementedError


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Attention(Q,K,V) = softmax(QKᵀ/√d_k) V.

    선형대수 직관: QKᵀ 는 '모든 query-key 쌍의 내적'(유사도 행렬). softmax 로 가중치화한 뒤
    V 의 가중평균을 취한다 = 내용 기반 조회(soft hash map).

    Args:
        Q: shape (n_q, d_k). query.
        K: shape (n_k, d_k). key.
        V: shape (n_k, d_v). value.
        mask: shape (n_q, n_k) 또는 None. True/1 인 위치를 '가린다'(attention 금지).
              (예: causal mask 로 미래 토큰 차단.)
    Returns:
        out:     shape (n_q, d_v). 각 query 의 attention 결과.
        weights: shape (n_q, n_k). attention 가중치(행 합 1). 디버깅/시각화용.
    """
    # ── 길라잡이 ──────────────────────────────────────────────────────────
    # 1) d_k = Q.shape[-1]. scores = Q @ K.T / sqrt(d_k)        # (n_q, n_k)  유사도, √d_k 로 스케일
    # 2) mask 가 있으면: 가릴 위치의 score 에 매우 큰 음수(-1e9 또는 -inf)를 더한다
    #    → softmax 후 그 자리는 ≈0. (mask 가 bool 이면 scores = np.where(mask, -1e9, scores))
    # 3) weights = softmax_lastdim(scores)                      # (n_q, n_k) 행 합 1
    # 4) out = weights @ V                                      # (n_q, n_k)@(n_k, d_v) = (n_q, d_v)
    # 5) return out, weights
    # 흔한 실수: √d_k 스케일 누락(큰 d_k 에서 softmax 포화), mask 부호/브로드캐스팅.
    # TODO
    raise NotImplementedError


def causal_mask(n: int) -> np.ndarray:
    """자기회귀용 causal mask 생성. 위치 i 는 j>i (미래)를 못 본다.

    Args:
        n: 시퀀스 길이.
    Returns:
        mask: shape (n, n), bool. mask[i, j] = True 면 가림(= j > i, 상삼각 위쪽).
    """
    # ── 길라잡이 ──
    # 상삼각(대각 제외) 위치를 True 로. np.triu(np.ones((n,n), bool), k=1).
    # TODO
    raise NotImplementedError
