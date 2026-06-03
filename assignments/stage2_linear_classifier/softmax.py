"""Stage 2 — Softmax (cross-entropy) loss 스켈레톤. NumPy만.

naive 와 vectorized 는 동일한 (loss, dW)를 반환해야 한다.
gradient 검증은 test_softmax.py 의 수치 미분으로 한다.

길라잡이 수위: 개념·shape·함정까지만 진하게. gradient 의 핵심 식은 '무엇을/왜'만 적고
literal 코드는 비워둔다(직접 유도). 막히면 코치에게 단계적 힌트 요청.
"""
from typing import Tuple

import numpy as np


def softmax_loss_naive(W: np.ndarray, X: np.ndarray, y: np.ndarray,
                       reg: float) -> Tuple[float, np.ndarray]:
    """Softmax 손실과 gradient — 루프 버전.

    수식:
        s_i = X[i] @ W                       # (C,)
        p_i = softmax(s_i)                   # (C,) 확률, 합 1
        loss = -(1/N) sum_i log p_{i, y_i}  +  reg * sum(W*W)   (cross-entropy + L2)

    gradient 직관 (외워두면 평생 쓰는 결과):
        softmax+cross-entropy 를 점수 s 로 미분하면 놀랍도록 깔끔하다:
            dL/ds_i = p_i - onehot(y_i)      # "예측 확률에서 정답 1을 뺀 것"
        정답 클래스는 (p - 1), 나머지는 그대로 p. 이걸 X 와 연결하면 dW 가 된다. 직접 확인하라.
    C++ 직관: '예측 - 목표' = 오차 신호. 제어기의 error term 과 똑같은 모양이다.

    Args:
        W:   shape (D, C).
        X:   shape (N, D).
        y:   shape (N,), 값 0..C-1.
        reg: L2 정규화 계수.
    Returns:
        loss: float.
        dW:   shape (D, C).
    Note:
        반드시 numerically-stable softmax: 각 샘플 score 에서 max 를 빼고 exp.
        (Stage 0 softmax_rows 의 그 트릭. 안 하면 exp overflow → NaN.)
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 0) N, C 준비. dW = np.zeros_like(W), loss = 0.0.
    # 1) for i in range(N):
    #      scores = X[i] @ W (C,) → '최댓값을 빼고' exp → 합으로 나눠 확률 p (C,) 를 만든다(안정 softmax).
    #      이 샘플의 loss 기여 = -log(p[y[i]]) 를 누적.
    # 2)   gradient 기여: 위 'gradient 직관'의 dL/ds = p - onehot(y) 를 만든 뒤,
    #      그것을 X[i] 와 결합해 dW 에 누적한다(어떤 외적/열 갱신이 될지 직접 유도 ← 핵심).
    # 3) 평균화(/N) 후 정규화 항(loss 에 reg*sum(W*W), dW 에 그 미분)을 더한다.
    # 4) 검산: vectorized 와 일치, 그리고 W=0 일 때 loss ≈ log(C) (test 가 검사).
    # TODO
    raise NotImplementedError


def softmax_loss_vectorized(W: np.ndarray, X: np.ndarray, y: np.ndarray,
                            reg: float) -> Tuple[float, np.ndarray]:
    """위와 동일한 loss/gradient를 루프 없이 계산.

    C++ 직관: 모든 샘플의 'p - onehot' 오차 행렬 (N, C) 를 한 번에 만든 뒤,
              X 와의 단일 행렬곱으로 dW 를 누적한다. SVM 의 mask 트릭과 같은 구조.

    Args:
        W:   shape (D, C).
        X:   shape (N, D).
        y:   shape (N,).
        reg: L2 정규화 계수.
    Returns:
        loss: float.
        dW:   shape (D, C).  naive 버전과 일치해야 함.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # [forward / loss]
    # 1) scores = X @ W → (N, C). 행별 max 를 빼고(keepdims!) exp → 행별 합으로 나눠 P (N, C).
    #    (Stage 0 softmax_rows 를 그대로 재사용해도 좋다.)
    # 2) 정답 확률만 뽑기: P[np.arange(N), y] → (N,). loss = -log(그것).mean() + reg*sum(W*W).
    #
    # [gradient] — 깨달음 지점. literal 답은 비워둔다.
    # 3) 오차 행렬 dscores = P - onehot(y) 를 만든다. onehot 은 'P 의 정답 위치에서 1 을 빼는 것'과
    #    같다 → 새 행렬을 또 만들 필요 없이 P 사본의 정답 칸에서 1 을 빼면 된다. 그 뒤 N 으로 나눈다.
    # 4) 이 (N, C) 오차를 X (N, D) 와 어떻게 곱해야(어느 쪽 transpose?) (D, C) dW 가 나오는지 유도하라.
    #    마지막에 정규화 미분을 더한다.
    # 5) 검산: naive 와 rel_error < 1e-7, 수치 gradient 와 < 1e-6.
    # TODO
    raise NotImplementedError
