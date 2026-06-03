# Stage 6 — PyTorch 전환 (🚧 stub)

> 아직 스켈레톤 미생성. Stage 5를 끝낸 뒤 "다음 과제 생성해줘"라고 하면 채운다.
> 이 단계부터 `requirements.txt`의 torch 줄 주석을 풀고 설치한다.

## 학습 목표
Stage 3~5에서 손으로 짠 것을 PyTorch로 **재구현**하며 "라이브러리가 어디를 대신했는가"를
1:1로 대조한다. tensor, autograd, `nn.Module`, optimizer, DataLoader를 체득한다.

## 대응 강의
CS231n Assignment 2 — PyTorch on CIFAR-10.

## 예정 내용
- `tensor_basics.py`: numpy ↔ tensor, broadcasting, `.backward()`로 Stage 3 gradient 재현.
- `autograd_vs_manual.py`: 같은 2-layer net을 (a) 직접 backward (b) autograd로 — 결과 일치 확인.
- `nn_module_net.py`: `nn.Linear`/`nn.Conv2d`로 Stage 4~5 재작성.
- `train_cifar10.py`: DataLoader + optimizer + 학습/검증 루프 (단, `fit()` 같은 통짜 호출 금지 —
  루프는 직접 작성해 step을 눈으로 본다).
- 셀프테스트: autograd gradient ↔ 수동 gradient 일치, 작은 배치 과적합, accuracy sanity.

## 핵심 깨달음
`loss.backward()` 한 줄이 Stage 3~5에서 네가 페이지 가득 짠 chain rule 전부다.
optimizer.step()이 Stage 2의 `W -= lr * dW` 루프다. 블랙박스가 아니라 "내가 아는 그것".
