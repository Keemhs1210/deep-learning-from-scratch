# 04. Transformer — self-attention (BEV 융합 · 궤적 예측)

## 한 줄
**attention**으로 시퀀스/집합 내 모든 원소가 서로를 직접 참조해 관계를 학습하는 구조.
자율주행의 멀티센서 BEV 융합, 주변 agent 간 상호작용·궤적 예측의 주력.

## 직관
각 토큰이 "내게 중요한 다른 토큰"을 골라 정보를 가져온다 = **내용 기반 조회(content addressing)**.
- **Query/Key/Value**: 토큰마다 Q(질문), K(색인), V(내용)를 만든다.
  유사도 `Q·K`가 클수록 그 V를 많이 가져온다. C++ 직관: 키로 조회하는 연관배열(hash map)의
  '부드러운(soft)' 버전 — 하나만 고르는 대신 가중평균.
- **순서 정보 없음** → **positional encoding**으로 위치를 주입(시퀀스), 또는 좌표 임베딩(공간).

## 핵심 식 (scaled dot-product attention)
```
Attention(Q,K,V) = softmax( Q Kᵀ / √d_k ) V
```
- `Q Kᵀ` (n×n): 모든 토큰 쌍의 유사도 행렬. √d_k로 나눠 softmax 포화 방지.
- **multi-head**: Q/K/V를 여러 부분공간으로 쪼개 병렬 attention → 다양한 관계 동시 포착.
- **causal mask**: 미래 토큰을 가리면 자기회귀(GPT) 생성. (→ Stage 7 nanoGPT)

## 블록 구조
`[multi-head attention] → 잔차+LayerNorm → [MLP] → 잔차+LayerNorm` 을 N번 쌓음.
인코더(양방향)·디코더(causal+cross-attention) 조합으로 seq2seq.

## 자율주행 연결
- **BEVFormer/BEV 융합**: 카메라 특징을 BEV 그리드 쿼리로 attention 융합.
- **궤적 예측(VectorNet/Wayformer 류)**: 차량·차선·보행자를 토큰화, agent 간 상호작용을 attention으로.
- **멀티모달 융합**: 카메라·LiDAR·지도 토큰을 cross-attention으로 결합.
- **end-to-end 플래닝(최신)**: 인지~계획을 하나의 attention 네트워크로.

## 흔한 오해 / 체크
- attention은 O(n²) 메모리/연산 → 토큰 많으면 병목(자율주행은 효율형 attention 활용).
- LayerNorm 위치(pre-LN이 학습 안정), warmup 스케줄이 수렴에 중요(→ [02 최적화](02_optimization_sgd_adam.md)).
- mask 부호/브로드캐스팅 실수 잦음(가릴 곳에 −∞ 더하기).

## 짝 실습
`labs/attention.py` — scaled dot-product attention + causal mask 직접 구현(루프 없이 행렬곱).
이어서 `assignments/stage7_rnn_transformer`에서 multi-head·블록·mini-GPT.

## 더 볼 것
"Attention Is All You Need"(2017) / Karpathy nanoGPT·"Let's build GPT" / CS231n Transformers.
