# 데이터 확대 실험 20k/40k/60k — 2026-11-13

**상태: REAL 캡셔닝·학습 3회 완료 / 공식 평가 BLOCKED.** 검색 수치는 Qwen 캡션 기반 **proxy**다. val/test 1,266/1,266은 이전 실험과 같은 이미지로 고정했으므로 [CLIP_RANK_001](CLIP_RANK_001.md) 등 이전 결과와 직접 비교할 수 있다.

## 데이터

- BG60K `imgs_0,1,2,3,5,6,7,8`(masks 제외)을 JD 공유 링크에서 Mac으로 받아 서버로 올렸다. 서버에서 직접 받는 방법은 링크가 로그인 쿠키를 요구해 막혔다(302 → passport.jd.com).
  - 8개 zip의 SHA-256이 Mac 원본과 일치했다.
- manifest: `feat/qwen-captioning` 코드(`a9a0aac`)를 별도 작업 폴더 `~/workspaces/clip-adstyle-caption`에 풀어 기존 캡션과 같은 코드·환경으로 만들었다.
  - 50,638장 모두 valid.
  - 그중 3장은 `imgs_2.zip` 안의 `.ipynb_checkpoints/*-checkpoint.png`로, 원본과 같은 바이트의 복사본이다.
- 캡셔닝: Qwen3-VL-4B `ebb281ec…`, 프롬프트 `background-style-v2`, batch 32로 실행했다.
  - 50,638장, 실패 0, 2시간 14분(약 0.16초/장).
- 합치기: `results/data-expand-20261113/extend_data.py`.
  - 기존 12,658장의 manifest·캡션·split 배정은 그대로 두고, 새 이미지는 train에만 넣었다.
  - 새 이미지 중 기존 val/test와 SHA-256이 같거나(308) pHash Hamming 거리가 4 이하인(308) 것이 속한 중복 그룹 316개는 통째로 제외했다. 같은 이미지가 여러 묶음에 중복으로 들어 있어, 이 처리를 하지 않으면 test 누수가 생긴다.
  - Jupyter 복사본 3장도 제외했다.
- 결과: train **60,145** (기존 10,126 + 새 50,019), val 1,266, test 1,266. 산출물은 서버 `data/processed/qwen-all-ready`.

## 학습 설정

[CLIP_RANK_001](CLIP_RANK_001.md)에서 고른 설정을 그대로 썼다.

- LoRA r16 α32 (vision q/v), batch 128, lr 2e-4, fp16, 6 epoch, seed 42.
- 20k와 40k는 `--train-limit`로 train 중복 그룹을 seed 42로 무작위 선택했다. 기존·새 이미지가 섞인다.

| 실험 | train 행 | step | 학습 루프 | peak VRAM | 최종 val loss |
|---|---|---|---|---|---|
| 10k (r16, 8 epoch) | 10,126 | 632 | 853초 | 3.16GB | 2.00 |
| 20k | 약 20,000 | 936 | 1,208초 | 3.0GB | 1.92 |
| 40k | 약 40,000 | 1,872 | 2,471초 | 3.0GB | 1.83 |
| 60k (전체) | 60,145 | 2,814 | 3,737초 | 3.0GB | **1.77** |

데이터 로딩 단계에서 매 실행마다 이미지 63,000장의 SHA-256을 확인하느라 실행당 약 10분이 추가로 든다.

## Proxy 검색 지표

각 실험에서 val R@5가 가장 높은 checkpoint를 골랐다.

| 실험 | 선택 checkpoint | val R@5 | test R@1 | test R@5 | test R@10 | test MedR |
|---|---|---|---|---|---|---|
| base | – | 0.189 | 0.100 | 0.196 | 0.252 | 77 |
| 10k | r16 step 474 | 0.684 | 0.409 | 0.681 | 0.770 | 2 |
| 20k | step 624 (epoch 3) | 0.706 | 0.425 | 0.703 | 0.795 | 2 |
| 40k | step 1872 (epoch 5) | 0.732 | 0.453 | **0.733** | 0.814 | 2 |
| 60k | step 938 (epoch 1) | **0.747** | **0.459** | 0.724 | 0.821 | 2 |

60k의 epoch별 test R@5는 epoch 0~5 순서로 0.708, 0.724, 0.738, 0.737, 0.735, 0.734다. val 기준으로는 epoch 1이 선택됐지만, epoch 2 이후 test는 0.735~0.738로 40k와 같은 수준이다.

## 결론

- **데이터를 늘리면 확실히 좋아진다.** test R@5는 1만 장 0.681 → 2만 장 0.703 → 4만 장 0.733으로 올랐다. 4만 장의 개선 폭(+5.2%p)은 표준오차(약 ±1.3%p)의 약 4배다. R@1도 0.409에서 0.453~0.459로 올랐다.
- **4만 장에서 6만 장 구간은 거의 평평하다.** test R@5 0.724~0.738, val loss는 소폭 개선에 그쳤다. 지금 모델 용량과 proxy 기준에서는 4만~6만 장 근처가 포화점으로 보인다.
- 이후 기본 후보는 **60k step 938**(val 기준 선택)이다. val과 test가 모두 상위권인 40k step 1872도 대안이 될 수 있다. 사람 평가로 둘 중 하나를 확정해야 한다.
- 남은 개선 축은 사람 평가로 proxy 상한을 확인하는 것, 그리고 rank를 더 키우거나 text encoder를 함께 학습하는 것이다. 후자는 저장소 규칙 변경이 필요하다.

## 데모용 버전별 index

`results/data-expand-20261113/build_version_indexes.py`로 버전마다 test 1,266장 index를 만들었다. 경로는 `indexes/versions/<name>-test`이고, index에 기록된 adapter SHA-256이 각 adapter 파일과 일치한다.

| 버전 | adapter | SHA-256 앞자리 |
|---|---|---|
| base | 없음 (원본 CLIP) | – |
| lora-10k | `results/clip/qwen-rank-r16/checkpoint-000474` | `e125bb0f` |
| lora-20k | `results/clip/qwen-data-20k/checkpoint-000624` | `9e887ae7` |
| lora-40k | `results/clip/qwen-data-40k/checkpoint-001872` | `9a44acc3` |
| lora-60k | `results/clip/qwen-data-all/checkpoint-000938` | `8b963f6d` |

## 산출물

- 로컬:
  - `results/data-expand-20261113/`: 파이프라인 스크립트, 로그, proxy-eval.json, version_indexes.json
  - `results/clip/qwen-data-{20k,40k,all}/`: epoch 끝 adapter
  - `indexes/versions/`
- 서버:
  - step별 checkpoint 전체(20k 11GB, 40k 30GB, 60k 58GB)
  - 캡셔닝 작업 폴더 40GB(zip과 추출 이미지)
  - 새 캡션 `~/workspaces/clip-adstyle-caption/data/captions/bg60k_new8_full_v2.jsonl`
