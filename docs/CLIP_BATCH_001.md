# 배치 크기 실험 A/B — 2026-11-13

**상태: REAL 학습 2회 완료 / 공식 평가 BLOCKED.** [CLIP_FULL_001](CLIP_FULL_001.md)(batch16)과 같은 데이터·split·seed·LoRA(r4 α8, vision q/v)·fp16에서 배치 크기만 바꿨다. 검색 수치는 Qwen 캡션 기반 **proxy**다.

## 설정과 자원

| 실험 | batch × accum | lr | epoch / step | 학습 루프 | peak VRAM |
|---|---|---|---|---|---|
| full-001 (기준) | 16 × 2 | 1e-4 | 10 / 3,160 | 1,232초 | 1.11GB |
| A | 64 × 1 | 1e-4 | 8 / 1,264 | 880초 | 1.96GB |
| B | 128 × 1 | 2e-4 | 8 / 632 | 839초 | 3.15GB |

A, B 모두 매 epoch val loss가 개선되어 early stop 없이 끝났다. **val loss는 배치 크기만큼 in-batch negative 수가 달라 실험 간 비교가 불가능하다**(batch16 0.73, A 1.65, B 2.16). 실험 간 비교는 proxy 검색 지표로만 한다.

## Proxy 검색 지표 — 각 실험의 val R@5 최고 checkpoint

| 실험 | 선택 checkpoint | val R@5 | test R@1 | test R@5 | test R@10 | test MedR |
|---|---|---|---|---|---|---|
| base | – | 0.189 | 0.100 | 0.196 | 0.252 | 77 |
| full-001 batch16 | epoch8 (step 2844) | 0.665 | 0.384 | 0.667 | 0.774 | 2 |
| A batch64 | epoch7 (step 1264) | 0.644 | 0.389 | 0.666 | 0.767 | 2 |
| B batch128 lr2e-4 | epoch7 (step 632) | 0.660 | **0.397** | 0.667 | 0.770 | 2 |

epoch별 test R@5:

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| batch16 | 0.555 | – | 0.631 | – | 0.655 | – | 0.660 | – |
| A batch64 | 0.528 | 0.584 | 0.617 | 0.630 | 0.632 | 0.650 | 0.659 | 0.666 |
| B batch128 | 0.532 | 0.606 | 0.630 | 0.648 | 0.658 | 0.660 | 0.673 | 0.667 |

## 결론

- **배치를 4~8배 키워도 최종 성능은 사실상 같다**(test R@5 0.666~0.667). R@1은 B가 0.397로 가장 높지만 1,266 질의의 표준오차가 약 ±1.4%p라 차이는 오차 범위 안이다.
- B는 같은 성능에 optimizer step이 1/5이고 학습 시간도 가장 짧다(839초). 이후 실험의 기본 설정으로 쓰기 좋다.
- 정체 구간(R@5 약 0.66)의 원인이 in-batch negative 부족은 아니다. 남은 후보: (1) 데이터 양(2,000→10,126에서 큰 개선이 있었음), (2) LoRA 용량(rank 4; target은 규칙상 q/v 고정이므로 rank만 조정 가능), (3) proxy 자체의 한계(비슷한 Qwen 캡션이 많아 정답 1장을 맞히는 데 상한이 있음). (3)은 사람 평가로만 확인할 수 있다.
- adapter SHA: A step1264 `e46265a3…eb6d`, B step632 `190bfb60…6ea1`.

## 산출물

로컬 `results/clip-batch-20261113/`(실행 스크립트·로그·GPU 사용·proxy-eval.json), `results/clip/qwen-batch-{A,B}/`(run.json, events, epoch 끝 adapter). 서버에는 step별 checkpoint 전체(A 5.3GB, B 2.7GB).
