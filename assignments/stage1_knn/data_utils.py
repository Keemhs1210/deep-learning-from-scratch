"""Stage 1 — 데이터 분할 유틸 스켈레톤. NumPy만 사용한다.

본문에는 길라잡이 주석 + # TODO + raise NotImplementedError 만 둔다(정답 코드는 직접).
"""
from typing import Tuple

import numpy as np


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """데이터를 train/val/test로 셔플 후 분할.

    개념(왜 이게 ML의 뼈대인가):
        - train: 모델이 본다(학습).
        - val:   하이퍼파라미터(k, lr, reg…)를 '고르는' 데 쓴다. 모델이 직접 학습하진 않지만,
                 우리가 val 점수를 보고 선택하므로 '간접적으로' 정보가 샌다.
        - test:  최종 성능 보고용. 단 한 번만 본다. 튜닝에 쓰면 점수가 부풀려진다(self-deception).
    C++ 직관: test set은 'const'다 — 개발 중엔 읽기조차 하지 마라. 만지면 정직성이 깨진다.

    Args:
        X: shape (N, D). feature 행렬.
        y: shape (N,). 정수 레이블.
        val_ratio:  검증셋 비율 (0~1).
        test_ratio: 테스트셋 비율 (0~1). val_ratio + test_ratio < 1 이어야 한다.
        seed: 셔플 재현용 난수 시드(같은 seed → 같은 분할).
    Returns:
        (X_train, y_train, X_val, y_val, X_test, y_test)
        각 X_*는 (n_*, D), y_*는 (n_*,). 세 부분은 서로소이고 합치면 원본 N개.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) N = X.shape[0]. 0..N-1 인덱스를 '섞는다'. 절대 X, y 를 따로 섞지 마라
    #    (짝이 깨진다!). 인덱스 한 벌을 섞어 X[idx], y[idx] 에 똑같이 적용해야 짝이 유지된다.
    #       rng = np.random.default_rng(seed); perm = rng.permutation(N)
    # 2) 경계 계산: n_test = int(N * test_ratio), n_val = int(N * val_ratio).
    #    perm 을 [test 구간 | val 구간 | 나머지 train] 으로 슬라이싱한다. (순서는 일관되게만 하면 됨)
    #    흔한 실수: 반올림 때문에 합이 N 이 안 맞을 수 있다 → train 을 '나머지 전부'로 잡으면 안전.
    # 3) 각 구간 인덱스로 X, y 를 동시에 인덱싱해 6개를 반환.
    # 4) 검산: len(tr)+len(va)+len(te) == N, 세 인덱스 집합이 겹치지 않음(disjoint).
    # TODO
    raise NotImplementedError


def accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """분류 정확도 (맞춘 비율).

    Args:
        y_pred: shape (N,). 예측 레이블.
        y_true: shape (N,). 정답 레이블.
    Returns:
        0.0 ~ 1.0 사이 float.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) (y_pred == y_true) 는 bool 배열. bool 의 평균이 곧 '맞춘 비율'이다
    #    (True=1, False=0 으로 취급되므로 mean 이 정확도). 루프 불필요.
    # 2) 흔한 실수: int 나눗셈. np.mean 을 쓰면 자동으로 float.
    # TODO
    raise NotImplementedError
