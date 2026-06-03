# Stage 8 — 실전 진단 루프 (🚧 stub)

> 아직 스켈레톤 미생성. Stage 7을 끝낸 뒤 "다음 과제 생성해줘"라고 하면 채운다.

## 학습 목표
라이브러리가 **대신 해주지 않는 "결정"의 영역** — 과적합/과소적합 진단, learning rate·
정규화·구조 선택, 학습 곡선 읽기 — 을 실제 데이터셋에서 체계적으로 연습한다.

## 대응 강의
종합 (CS231n "training neural networks" 파트 / MIT 6.S191 / Berkeley CS182 실무 팁).

## 예정 내용
- `diagnose.py`: train/val loss·accuracy 곡선 로깅, gap 기반 과적합/과소적합 판정 헬퍼.
- `lr_finder.py`: learning rate sweep (loss vs lr 곡선)으로 적정 범위 찾기.
- `hparam_search.py`: random/grid search 루프 — 검증셋으로만 고르고 test는 마지막 한 번.
- `regularization_lab.py`: weight decay / dropout / data augmentation 효과 비교.
- 체크리스트 기반 회고: "loss가 안 떨어진다 / val만 나쁘다 / 둘 다 나쁘다"별 처방.

## 핵심 태도
여기엔 정답 함수가 적다. 대신 **실험을 설계하고 곡선을 해석하는 판단**을 기른다.
코치는 네 실험 로그를 보고 "다음에 뭘 바꿔볼지"를 같이 결정한다.
