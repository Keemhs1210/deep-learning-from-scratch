# 06. Self-Supervised Learning — 레이블 없이 표현 학습 (SimCLR · DINO)

## 한 줄
사람이 단 레이블 없이, 데이터 자체에서 만든 '구실 과제(pretext task)'로 좋은 표현을 학습한다.
자율주행처럼 **레이블은 비싸고 미가공 데이터는 무한한** 도메인의 핵심 전략.

## 왜 자율주행에 결정적인가
- 차량은 하루에 수 TB의 카메라/LiDAR를 쏟아낸다. 그런데 **레이블링(박스/세그)은 느리고 비싸다.**
- SSL로 미가공 주행 로그에서 **사전학습(pretrain)** → 적은 레이블로 미세조정(finetune) →
  검출·세그·깊이 성능↑. "레이블 효율(label efficiency)"이 곧 비용/속도 경쟁력.

## 대표 접근 1: 대조 학습 (Contrastive, SimCLR)
직관: "같은 것의 두 변형은 가깝게, 다른 것끼리는 멀게." (표현공간에서 끌어당기고 밀어낸다)
- 한 이미지에 **서로 다른 augmentation 2개**(crop/color/blur) → positive pair.
- 같은 배치의 다른 이미지들 → negative.
- **NT-Xent / InfoNCE 손실**: 정규화된 임베딩의 코사인 유사도를 온도 τ로 나눠 softmax,
  positive를 정답으로 하는 cross-entropy.
  ```
  L_i = − log [ exp(sim(zᵢ,zᵢ⁺)/τ) / Σ_{k≠i} exp(sim(zᵢ,z_k)/τ) ]
  ```
  → 분자(끌어당김) vs 분모의 negative들(밀어냄). 선형대수로 보면 **유사도 행렬 + 행별 softmax**.

## 대표 접근 2: 자기증류 (DINO, BYOL — negative 없이)
- student/teacher 두 네트워크. teacher는 student의 **지수이동평균(EMA)**.
- 같은 이미지의 다른 뷰에 대해 student가 teacher 출력을 맞추도록(증류). negative pair 불필요.
- centering+sharpening으로 붕괴(collapse, 모두 같은 출력으로 퇴화) 방지.
- ViT와 결합한 DINO는 레이블 없이도 객체 경계가 드러나는 attention map으로 유명.

## 다른 갈래 (참고)
- **Masked modeling**(MAE, BEiT): 입력 일부를 가리고 복원. (NLP의 BERT를 비전/포인트클라우드로)
- 포인트클라우드 SSL: LiDAR 점군의 가림/대조로 3D 표현 사전학습.

## 핵심 디테일 (망치기 쉬움)
- **augmentation 설계가 성능의 절반**. 무엇을 불변으로 둘지가 표현을 결정.
- 대조학습은 **negative 수(배치 크기)** 에 민감 → 큰 배치/메모리뱅크.
- **붕괴(collapse)** 경계: 모든 임베딩이 한 점으로 → 손실은 낮아도 쓸모없음. 정규화/EMA/centering로 방지.
- 임베딩은 반드시 **L2 정규화**(코사인 유사도 전제).

## 자율주행 연결
- 미가공 주행 영상으로 백본 사전학습 → 소량 레이블로 perception 미세조정(레이블 비용↓).
- 멀티뷰/멀티센서를 자연스러운 positive pair로(같은 장면의 카메라↔LiDAR).
- 시간적 일관성(연속 프레임)을 pretext로 → 추적/모션 표현.

## 짝 실습
`labs/simclr.py` — L2 정규화 + 유사도 행렬 + **NT-Xent(InfoNCE) 손실**을 NumPy로 직접.
(네트워크 학습은 PyTorch 단계에서. 여기선 SSL의 심장인 대조 손실의 구조를 손에 익힌다.)
검증: 정렬된 pair는 낮은 손실, 무작위는 높은 손실, self가 분모에서 제외되는지.

## 더 볼 것
SimCLR(Chen 2020) / MoCo / BYOL / DINO(Caron 2021) / MAE(He 2021) / CS231n A3 Self-Supervised 노트북.
