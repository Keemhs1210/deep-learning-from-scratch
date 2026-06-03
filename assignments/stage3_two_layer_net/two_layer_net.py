"""Stage 3 — 2-layer fully-connected net 스켈레톤. NumPy만.

구조: affine - ReLU - affine - softmax.
backward(역전파)를 직접 chain rule로 구현하는 것이 이 단계의 핵심이다.
중간 활성값을 명시적 지역변수로 들고 있어야 backward가 깔끔하다(breakpoint 친화적).

선형대수 직관 (이 파일 전체의 뼈대)
---------------------------------
- affine  out = A @ W + b 는 '선형사상(linear map)'이다. W 의 각 열은 입력공간의 한 방향(detector),
  A @ W 는 그 방향들에 입력을 투영(projection)해 점수를 매기는 것.
- chain rule 의 backward 는 두 가지 표준 패턴으로만 이뤄진다. 외워두면 평생 쓴다:
    (1) 입력으로 흐르는 gradient = upstream @ W.T
        → transpose(W.T)는 '역방향 사상(adjoint)'. 점수공간의 오차를 입력공간으로 되돌린다.
    (2) 가중치 gradient = A.T @ upstream
        → 이건 '외적(outer product)의 합'이다: sum_i  a_i ⊗ g_i.
          각 샘플이 W 에 rank-1 업데이트를 하나씩 더하는 것(임베디드의 누산기와 같다).
    (3) bias gradient = upstream.sum(axis=0)
        → b 는 모든 샘플에 똑같이 더해졌으므로, 미분은 배치 축으로 그냥 합산.
  이 (1)(2)(3) 세 줄이 Stage 4의 affine_backward, 나아가 PyTorch autograd 가 대신하는 전부다.

본문에는 길라잡이 주석 + # TODO + raise NotImplementedError 만 둔다(정답 코드는 직접).
"""
from typing import Dict, List, Optional, Union

import numpy as np


class TwoLayerNet:
    """은닉층 1개(ReLU) 신경망.

    파라미터는 self.params dict에 보관:
        'W1': (D, H), 'b1': (H,), 'W2': (H, C), 'b2': (C,)
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int,
                 weight_scale: float = 1e-3, seed: int = 0) -> None:
        """파라미터 초기화.

        선형대수 직관: W1 (D, H) 은 입력 D차원을 은닉 H차원으로 보내는 선형사상의 행렬.
        H 개의 '특징 방향'을 무작위로 깔아두고, 학습이 그 방향들을 데이터에 맞게 회전시킨다.

        Args:
            input_dim:  D. 입력 feature 차원.
            hidden_dim: H. 은닉 유닛 수.
            num_classes: C. 클래스 수.
            weight_scale: W 초기화 표준편차.
            seed: 재현용 시드.
        Effect:
            self.params['W1','b1','W2','b2'] 채우기. W는 정규분포 * weight_scale, b는 0 벡터.
        """
        self.params: Dict[str, np.ndarray] = {}
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # 1) rng = np.random.default_rng(seed).
        # 2) W1 = weight_scale * rng.normal(size=(D, H)),  b1 = np.zeros(H).
        #    W2 = weight_scale * rng.normal(size=(H, C)),  b2 = np.zeros(C).
        #    (W 를 0 으로 두면 모든 은닉 유닛이 똑같이 학습돼 대칭이 안 깨진다 → 반드시 난수.)
        # TODO
        raise NotImplementedError

    def loss(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        reg: float = 0.0,
    ) -> Union[np.ndarray, "tuple[float, Dict[str, np.ndarray]]"]:
        """Forward + (y가 있으면) backward.

        Args:
            X:   shape (N, D).
            y:   shape (N,) 또는 None.
            reg: L2 정규화 계수 (W1, W2 모두에 적용; b는 보통 제외).
        Returns:
            - y is None  → scores: shape (N, C).  (추론 모드)
            - y 주어짐    → (loss: float, grads: dict). grads는 'W1','b1','W2','b2' 키.

        데이터 흐름(shape를 끝까지 추적하라):
            X (N,D) --affine1--> h_in (N,H) --ReLU--> h (N,H) --affine2--> scores (N,C) --softmax--> loss
        역전파는 정확히 그 역순으로 gradient 를 되돌린다.
        """
        W1, b1 = self.params["W1"], self.params["b1"]
        W2, b2 = self.params["W2"], self.params["b2"]

        # ── 길라잡이: forward ────────────────────────────────────────────
        # 1) h_in   = X @ W1 + b1        # (N,D)@(D,H)=(N,H), +b1 은 (H,) 브로드캐스팅
        # 2) h      = relu(h_in)         # (N,H). ReLU mask( h_in>0 )를 backward 용으로 기억해둘 것.
        # 3) scores = h @ W2 + b2        # (N,H)@(H,C)=(N,C)
        #
        # 추론 모드: y 가 없으면 여기서 scores 만 돌려준다.
        # if y is None:
        #     return scores

        # ── 길라잡이: loss ───────────────────────────────────────────────
        # 4) 안정 softmax(행별 max 빼고 exp/정규화) → 확률 P (N,C). (Stage 2 softmax 재사용 가능)
        # 5) data_loss = -log(P[정답]).mean(),  reg_loss = reg*(sum(W1^2)+sum(W2^2)),  loss = 합.

        # ── 길라잡이: backward (chain rule, 위 '선형대수 직관' (1)(2)(3) 패턴을 그대로 적용) ──
        # 6) dscores = (P - onehot(y)) / N            # (N,C)  ← softmax+CE 의 표준 결과
        # 7) 2번째 affine 의 역전파:
        #      dW2 = h.T @ dscores  (+ reg 미분)      # 패턴(2): (H,N)@(N,C)=(H,C)
        #      db2 = dscores.sum(axis=0)              # 패턴(3)
        #      dh  = dscores @ W2.T                   # 패턴(1): 오차를 은닉공간으로 되돌림 (N,H)
        # 8) ReLU 의 역전파:
        #      dh_in = dh * (ReLU mask)               # forward 때 양수였던 자리만 통과(나머지 0)
        # 9) 1번째 affine 의 역전파:
        #      dW1 = X.T @ dh_in  (+ reg 미분)        # 패턴(2): (D,N)@(N,H)=(D,H)
        #      db1 = dh_in.sum(axis=0)                # 패턴(3)
        #      (X 로의 gradient 는 입력층이라 필요 없음 — 보통 계산 생략)
        # 10) grads = {"W1":dW1, "b1":db1, "W2":dW2, "b2":db2}. reg 미분(2*reg*W)을 W1,W2 에 더했는지 확인.
        # 11) 검산: test 가 각 파라미터의 수치 gradient 와 rel_error<1e-5 비교. 작은 데이터 과적합도 확인.
        # TODO
        raise NotImplementedError

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 1e-2,
        reg: float = 0.0,
        num_iters: int = 100,
        batch_size: int = 64,
        seed: int = 0,
        verbose: bool = False,
    ) -> List[float]:
        """미니배치 SGD로 self.params 갱신.

        Args:
            X: (N, D), y: (N,). 나머지는 Stage 2와 동일한 의미.
        Returns:
            loss_history: list[float], 길이 num_iters.
        """
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # Stage 2 train 과 골격이 같다. 단지 파라미터가 4개라 업데이트가 루프/딕셔너리로 늘 뿐.
        # 1) rng 1번 생성(루프 밖). loss_history = [].
        # 2) for it in range(num_iters):
        #      idx = rng.integers(0, N, batch_size); Xb, yb = X[idx], y[idx]
        #      loss, grads = self.loss(Xb, yb, reg)
        #      for p in self.params:  self.params[p] -= learning_rate * grads[p]   # 네 파라미터 동시 갱신
        #      loss_history.append(loss)
        # TODO
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """클래스 예측.

        Args:
            X: shape (N, D).
        Returns:
            y_pred: shape (N,). scores argmax.
        """
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # 1) scores = self.loss(X)  (y=None 이면 scores 반환).
        # 2) np.argmax(scores, axis=1).
        # TODO
        raise NotImplementedError
