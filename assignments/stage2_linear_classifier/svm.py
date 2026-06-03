"""Stage 2 — Multiclass SVM (hinge) loss 스켈레톤. NumPy만.

naive(루프)와 vectorized 는 동일한 (loss, dW)를 반환해야 한다.
naive 로 '미분이 어디서 나오는지'를 눈으로 익힌 뒤, 같은 결과를 벡터화한다.
gradient 가 맞는지는 test_svm.py 의 수치 미분 검증으로 확인한다.

길라잡이 수위(중요): 아래 주석은 '개념·shape 흐름·함정'까지만 진하게 준다.
gradient 를 실제로 조립하는 핵심 깨달음 부분은 '무엇을/왜'만 적고 literal 코드는 비워둔다.
막히면 README 안내대로 코치에게 단계적 힌트를 요청하라(살짝 → 구체 → 정답).
"""
from typing import Tuple

import numpy as np


def svm_loss_naive(W: np.ndarray, X: np.ndarray, y: np.ndarray,
                   reg: float) -> Tuple[float, np.ndarray]:
    """Multiclass SVM loss와 gradient — 루프 버전.

    수식:
        s_i = X[i] @ W                                   # (C,) 클래스별 점수
        margin_{i,j} = max(0, s_{i,j} - s_{i,y_i} + 1)   for j != y_i   (delta = 1)
        data_loss = (1/N) * sum_i sum_{j!=y_i} margin_{i,j}
        loss = data_loss + reg * sum(W*W)

    gradient 직관 (왜 이렇게 쌓이나 — 이걸 손으로 깨닫는 게 이번 과제의 핵심):
        margin > 0 인 오답 클래스 j 는 "정답보다 너무 가깝다"는 뜻 → 벌점이 발생한다.
        loss 를 W 로 미분하면, 그 위반 한 건당
            · 오답 클래스 j 의 가중치 열은 X[i] 방향으로,
            · 정답 클래스 y_i 의 가중치 열은 그 반대 방향으로
        움직여야 loss 가 준다. "어느 열에 +X[i], 어느 열에 -X[i] 가 들어갈지"를 직접 유도하라.
    C++ 직관: dW 는 W 와 같은 shape 의 '오차 누적 버퍼'. 각 샘플이 자기 기여분을 더해 넣는다.

    Args:
        W:   shape (D, C). 가중치 (bias는 X에 흡수되었다고 가정 가능).
        X:   shape (N, D). 입력 배치.
        y:   shape (N,). 정답 레이블 0..C-1.
        reg: L2 정규화 계수.
    Returns:
        loss: float.
        dW:   shape (D, C). W에 대한 gradient (naive↔vectorized 일치해야 함).
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 0) 준비: N, C 를 구하고, dW = np.zeros_like(W), loss = 0.0.
    # 1) for i in range(N): 샘플 i 의 점수 벡터 scores = X[i] @ W (shape (C,)) 를 구한다.
    #    정답 점수 scores[y[i]] 를 따로 들고 있어라(margin 계산에 반복 사용).
    # 2)   for j in range(C): j == y[i] 는 건너뛴다.
    #        margin = scores[j] - 정답점수 + 1 을 계산하고, margin > 0 일 때만:
    #          - loss 에 margin 을 누적하고,
    #          - dW 의 '관련된 두 열'에 X[i] 를 더하거나 빼서 기여를 누적한다.
    #            (어느 열에 +, 어느 열에 -? 위 'gradient 직관'에서 네가 유도한 대로. ← 여기가 핵심)
    # 3) 평균화: loss 와 dW 를 N 으로 나눈다. (sum 이 아니라 mean)
    # 4) 정규화 추가: loss 에는 reg*sum(W*W) 를, dW 에는 그 미분을 더한다.
    #    (reg*||W||^2 를 W 로 미분하면? 상수 계수에 주의 — 빠뜨리면 수치검증에서 바로 틀린다.)
    # 5) 검산: test_svm.py 의 수치 gradient 와 rel_error < 1e-5.
    # TODO
    raise NotImplementedError


def svm_loss_vectorized(W: np.ndarray, X: np.ndarray, y: np.ndarray,
                        reg: float) -> Tuple[float, np.ndarray]:
    """위와 동일한 loss/gradient를 루프 없이 계산.

    핵심 아이디어: gradient 를 'binary mask 행렬'로 표현한 뒤 X 와 행렬곱으로 한 번에 누적.
    "누가 margin 을 위반했는가"를 0/1 (N, C) 행렬로 만드는 게 요령이다.
    C++ 직관: naive 의 이중 루프(샘플마다 열에 더하고 빼던 것)를, mask 한 장에 모아
              X.T @ mask 단일 GEMM 으로 접는다. 같은 누적을 행렬곱이 대신한다.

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
    # [loss]
    # 1) scores = X @ W → (N, C).
    # 2) 각 행의 '정답 점수'를 뽑아야 한다. fancy indexing scores[np.arange(N), y] 가 (N,) 를 준다.
    #    이걸 (N, 1) 로 만들어(keepdims 효과) 모든 열에서 브로드캐스팅으로 빼면 margin 재료 완성.
    # 3) margins = max(0, scores - 정답점수 + 1). 단, '정답 열'은 margin 에서 제외해야 한다
    #    (자기 자신은 세지 않음) → 정답 위치를 0 으로 만들어라. loss 는 margins 합/N + reg항.
    #
    # [gradient] — 여기가 깨달음 지점. literal 답은 비워둔다.
    # 4) margin > 0 인 칸을 1, 아니면 0 인 mask 행렬 (N, C) 를 만든다.
    # 5) 문제: naive 에서 '정답 열'은 위반 횟수만큼 X[i] 를 빼야 했다. 그러므로 mask 의 정답 열에는
    #    1 이 아니라 "그 행에서 위반한 오답의 개수"에 해당하는 값을(부호 포함) 넣어야 한다.
    #    → 각 행의 위반 개수를 어떻게 세고, 정답 열에 어떤 값으로 기록할지 직접 정하라.
    # 6) 이렇게 만든 mask 를 X 와 어떻게 곱하면(어느 쪽을 transpose?) (D, C) dW 가 나오는지 유도하라.
    #    그 뒤 1/N 평균과 정규화 미분(2*reg*W 형태)을 더한다.
    # 7) 검산: naive 결과와 rel_error < 1e-7, 그리고 수치 gradient 와도 일치.
    # TODO
    raise NotImplementedError
