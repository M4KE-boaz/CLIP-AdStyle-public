# CLIP Vision LoRA 전체 train 학습 001 — 2026-11-13

**상태: REAL 학습 완료 / 공식 평가 BLOCKED (사람 라벨 없음).** 파일럿([CLIP_PILOT_001](CLIP_PILOT_001.md))과 같은 하이퍼파라미터로 train split 전체 10,126장을 학습했다. 데이터 양과 학습 길이의 효과만 비교하기 위해 나머지 설정은 바꾸지 않았다. 아래 검색 수치는 Qwen 캡션 기반 **proxy**다.

## 설정

| 항목 | 값 |
|---|---|
| 데이터 | 같은 split (train 10,126 / val 1,266 / test 1,266, seed42). `--train-limit` 없음, `--max-train-rows 12000` (ADR-024) |
| 학습 | fp16, batch16 × accum2, AdamW lr1e-4 wd0.01, LoRA r4 α8 (vision q/v), baseline InfoNCE, seed42 |
| 길이 | epochs10 / max-steps4000 / patience2 → 10 epoch 완주, 3,160 optimizer step (epoch당 316, 마지막 미완 배치 14장 제외) |
| 환경 | RTX PRO 5000 72GB, torch2.15.0+cu132, transformers4.57.6, peft0.21.2 |
| 코드 | main `68035de` + `exp/clip-full-train` 변경(서버 작업트리에 데모 브랜치 파일도 있었으나 학습 경로와 무관; `results/clip-full-20261113/git-status.txt`) |
| 시간·자원 | 학습 루프 1,232초(약 20.5분), 전체 wall 22분33초, peak VRAM 1.11GB, process RSS 2.7GB |

## val loss (1,266장)

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| step | 316 | 632 | 948 | 1264 | 1580 | 1896 | 2212 | 2528 | 2844 | 3160 |
| loss | 0.965 | 0.872 | 0.830 | 0.795 | 0.777 | 0.765 | 0.751 | 0.741 | 0.730 | **0.726** |

매 epoch 개선되어 early stop 없이 끝났다. 파일럿(2,000장) 최고는 1.155였다.

## Proxy 검색 지표 (Qwen 캡션 → 이미지)

| 모델 | val R@1 | val R@5 | test R@1 | test R@5 | test R@10 | test MedR |
|---|---|---|---|---|---|---|
| base | 0.088 | 0.189 | 0.100 | 0.196 | 0.252 | 77 |
| 파일럿 2,000장 step150 | 0.273 | 0.495 | 0.242 | 0.483 | 0.598 | 6 |
| 전체 epoch0 (316) | 0.314 | 0.570 | 0.294 | 0.555 | 0.660 | 4 |
| 전체 epoch2 (948) | 0.354 | 0.626 | 0.352 | 0.631 | 0.732 | 3 |
| 전체 epoch4 (1580) | 0.372 | 0.639 | 0.367 | 0.655 | 0.757 | 3 |
| 전체 epoch6 (2212) | 0.398 | 0.652 | 0.384 | 0.660 | 0.771 | 2.5 |
| **전체 epoch8 (2844)** | **0.399** | **0.665** | 0.384 | 0.667 | 0.774 | 2 |
| 전체 epoch9 (3160) | 0.392 | 0.659 | 0.387 | 0.657 | 0.764 | 2 |

## 해석

- 데이터 5배(2,000 → 10,126)로 같은 150 step 근처에서도 이미 개선(epoch0에서 test R@5 0.483 → 0.555), 학습을 늘리면 0.66대까지 오른다.
- val loss는 끝까지 조금씩 내려가지만 검색 지표는 **epoch 4~8에서 거의 포화**(R@5 0.64~0.67). 같은 설정으로 epoch만 더 늘리는 효과는 작다.
- **추천 checkpoint: epoch8 (step 2844)** — val R@5 최고로 선택(test 기준으로 고르지 않음). adapter SHA `ecb932ce…638d`. 마지막(step 3160) adapter SHA `4dec111c…b5ce`.
- 다음 개선 후보: batch 확대(현재 VRAM 1.1GB/72GB, in-batch negative 16개뿐), 데이터 추가(imgs 0~3, 5~8 약 19GB), 사람 질의 평가로 proxy와 실제 체감 비교. 이 수치는 같은 Qwen 캡션 분포 안의 정렬이며 사람 평가가 아니다.

## 산출물

- 로컬: `results/clip-full-20261113/` (실행 스크립트·로그·GPU 사용·proxy-eval.json), `results/clip/qwen-full-001/` (run.json, events.jsonl, best_checkpoint.json, epoch 끝 10개 checkpoint의 adapter, 각 약 0.85MB).
- 서버 `~/workspaces/clip-adstyle-train/results/clip/qwen-full-001/`: 3,160개 step checkpoint 전체(adapter + optimizer state, 약 14GB). resume은 같은 데이터/옵션으로 `--resume <checkpoint>`.
- 이 adapter로 만든 검색 인덱스는 아직 없다. 데모에 쓰려면 `build_gallery.py`로 새 인덱스를 만든다.
