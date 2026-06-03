# 밑바닥부터 딥러닝 — 스켈레톤 과제 저장소

C++/임베디드 배경 엔지니어를 위한 "직접 구현하며 배우는" 딥러닝 커리큘럼.
정답이 채워진 코드가 아니라, **네가 빈칸(`# TODO`)을 채울 스켈레톤**이다.
NumPy로 forward/backward를 손으로 구현한 뒤, 같은 것을 PyTorch로 재구현해
"라이브러리가 이 부분을 대신했구나"를 1:1로 체감하는 게 목표다.

## 핵심 원칙
1. **밑바닥 먼저, 라이브러리 나중.** Stage 0~5는 NumPy만. torch import 금지.
2. **블랙박스 금지.** `model.fit()` 대신 loss/gradient/update를 직접 짠다.
3. **breakpoint 친화적.** 한 줄 압축(컴프리헨션/람다) 대신 함수 단위로 풀어쓴다.
4. **셀프테스트로 검증.** 각 단계마다 수치 gradient 검증 등 sanity check가 붙어 있다.

## 설치
```powershell
pip install -r requirements.txt
```

## 첫 실행 (Stage 0)
```powershell
pytest assignments/stage0_numpy_warmup
```
모든 테스트가 `NotImplementedError`로 **빨갛게 실패**하는 게 정상이다.
`# TODO`를 채워가며 하나씩 초록색으로 바꾸면 된다.

## 진행 순서
| Stage | 주제 | 대응 강의 | 상태 |
|-------|------|-----------|------|
| 0 | NumPy 워밍업 (벡터화/브로드캐스팅/shape) | pythonic 기초 | ✅ 스켈레톤 |
| 1 | kNN + train/val/test 분할 | CS231n A1 | ✅ 스켈레톤 |
| 2 | 선형 분류기 (SVM/Softmax loss, SGD) | CS231n A1 | ✅ 스켈레톤 |
| 3 | 2-layer NN, 역전파 직접 구현 | CS231n A1 / Karpathy micrograd | ✅ 스켈레톤 |
| 4 | 모듈식 layer, 깊은 FC net, BN, Dropout | CS231n A2 | 🚧 stub |
| 5 | CNN을 NumPy로 (conv/pool fwd·bwd) | CS231n A2 | 🚧 stub |
| 6 | PyTorch 전환, CIFAR-10 | CS231n A2 | 🚧 stub |
| 7 | RNN/LSTM → attention/Transformer | Karpathy makemore·nanoGPT | 🚧 stub |
| 8 | 실전 진단 (과적합 진단, 튜닝 루프) | 종합 | 🚧 stub |

각 stage 폴더의 `README.md`에 학습 목표·풀이 순서·테스트 실행법이 있다.
커리큘럼 전체 맥락과 진행 상황은 [`CLAUDE.md`](CLAUDE.md)를 본다.

## 개념 노트 + 선형대수 실습 (`study_materials/`)
과제가 "구현"이라면, [`study_materials/`](study_materials/README.md)는 그 밑의 **개념 레퍼런스**다
(자율주행 지향). 막히면 여기서 이론을 확인한다.
- 선형대수: 벡터/행렬, **LU·QR·SVD** 분해 (+ 짝 실습 lab 스켈레톤).
- 딥러닝: 역전파, **SGD·Adam** 최적화, CNN, Transformer, Diffusion.
```powershell
pytest study_materials/linear_algebra/labs    # vector_ops, lu, qr, svd_pca
pytest study_materials/deep_learning/labs      # optimizers, attention
```
