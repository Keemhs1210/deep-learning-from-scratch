"""Stage 2 — 미니배치 SGD 학습 루프 스켈레톤. NumPy만.

손실함수(SVM/Softmax)를 부품처럼 갈아끼우고, train 루프는 공통이다.
이게 PyTorch의 optimizer.step()이 대신 해주는 바로 그 루프다 — 직접 짜서 정체를 본다.

본문에는 길라잡이 주석 + # TODO + raise NotImplementedError 만 둔다.
"""
from typing import List, Tuple

import numpy as np

from svm import svm_loss_vectorized
from softmax import softmax_loss_vectorized


class LinearClassifier:
    """선형 분류기 베이스. loss 함수는 서브클래스가 정의한다.

    설계(왜 이렇게 나누나): train/predict 의 '제어 흐름'은 손실함수와 무관하게 똑같다.
    그래서 공통 루프는 베이스에 두고, 갈아끼우는 부품(loss)만 서브클래스로 뺀다.
    C++ 직관: 가상 함수(virtual loss) 하나만 오버라이드하는 전략 패턴(strategy pattern).
    """

    def __init__(self) -> None:
        self.W = None  # shape (D, C)

    def loss(self, X_batch: np.ndarray, y_batch: np.ndarray,
             reg: float) -> Tuple[float, np.ndarray]:
        """서브클래스가 구현. (loss, dW) 반환. 여기선 추상."""
        raise NotImplementedError("서브클래스(LinearSVM/Softmax)에서 구현된다")

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 1e-3,
        reg: float = 1e-5,
        num_iters: int = 100,
        batch_size: int = 64,
        seed: int = 0,
        verbose: bool = False,
    ) -> List[float]:
        """미니배치 SGD로 self.W 학습.

        SGD 한 스텝의 본질: 전체 데이터가 아니라 '무작위 한 줌(batch)'으로 gradient 를 근사해
        W 를 기울기 반대로 한 걸음 옮긴다. 노이즈는 있지만 싸고, 보통 잘 수렴한다.
        C++ 직관: 음의 피드백 제어 루프. error 의 기울기(dW) 반대로 lr 만큼 보정 → 반복.

        Args:
            X: shape (N, D). 학습 입력.
            y: shape (N,). 정답 레이블 0..C-1.
            learning_rate: 스텝 크기(너무 크면 발산, 너무 작으면 거북이).
            reg: L2 정규화 계수.
            num_iters: SGD 반복 횟수.
            batch_size: 미니배치 크기.
            seed: 배치 샘플링 재현용 시드.
            verbose: True면 주기적으로 loss 출력.
        Returns:
            loss_history: 길이 num_iters의 list[float]. 각 iter의 loss(수렴 곡선 확인용).
        """
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # 0) N, D = X.shape. C = 클래스 수 = int(y.max()) + 1 (레이블이 0..C-1 라는 가정).
        # 1) W 초기화: self.W 가 None 이면 작은 난수로. shape 는 (D, C).
        #    rng = np.random.default_rng(seed); self.W = 0.001 * rng.normal(size=(D, C)).
        #    (스케일이 너무 크면 초기 loss 가 폭주한다.)
        # 2) loss_history = []. for it in range(num_iters):
        #    a) 배치 인덱스 샘플: idx = rng.integers(0, N, size=batch_size)  # 복원추출이면 간단/충분
        #       X_batch, y_batch = X[idx], y[idx].
        #    b) loss, grad = self.loss(X_batch, y_batch, reg)   # 서브클래스가 SVM/Softmax 분기
        #    c) 업데이트: self.W -= learning_rate * grad        # ← 이 한 줄이 SGD 의 핵심
        #    d) loss_history.append(loss). verbose 면 가끔 print.
        # 3) 흔한 실수: rng 를 루프 '안'에서 매번 새로 만들면 같은 배치만 뽑힌다. 루프 밖에서 1번 생성.
        # 4) 검산: test_linear_classifier.py — loss 가 점차 감소, 분리 가능한 데이터면 정확도 > 0.95.
        # TODO
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """학습된 W로 클래스 예측.

        Args:
            X: shape (N, D).
        Returns:
            y_pred: shape (N,). 각 행에서 score가 최대인 클래스 인덱스.
        """
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # 1) scores = X @ self.W → (N, C).
        # 2) 행별 최댓값 위치 = np.argmax(scores, axis=1) → (N,). 그게 예측 레이블.
        #    (axis 를 빠뜨리면 전체에서 하나의 인덱스만 나온다 — 흔한 실수.)
        # TODO
        raise NotImplementedError


class LinearSVM(LinearClassifier):
    """hinge loss를 쓰는 선형 분류기."""

    def loss(self, X_batch: np.ndarray, y_batch: np.ndarray,
             reg: float) -> Tuple[float, np.ndarray]:
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # svm_loss_vectorized(self.W, X_batch, y_batch, reg) 를 그대로 호출해 (loss, dW) 반환.
        # (베이스 train 이 이 메서드를 불러 grad 를 얻는다.)
        # TODO
        raise NotImplementedError


class Softmax(LinearClassifier):
    """cross-entropy loss를 쓰는 선형 분류기."""

    def loss(self, X_batch: np.ndarray, y_batch: np.ndarray,
             reg: float) -> Tuple[float, np.ndarray]:
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # softmax_loss_vectorized(self.W, X_batch, y_batch, reg) 를 호출해 (loss, dW) 반환.
        # TODO
        raise NotImplementedError
