# CLIP Vision LoRA 실제 파일럿 001 — 2026-11-12

**상태: REAL 학습 완료 / 공식 평가 BLOCKED (사람 라벨 없음).** 실제 Qwen 5필드 캡션(`style_caption_en`)과 BG60K imgs_4+9 이미지로 [QWEN_DELIVERY_READINESS](QWEN_DELIVERY_READINESS.md)의 고정 명령을 그대로 실행했다. 아래 검색 수치는 Qwen pseudo-label 기반 **proxy**이며 human relevance P@5/nDCG@5가 아니다.

## 환경·데이터

| 항목 | 값 |
|---|---|
| GPU 서버 | NVIDIA RTX PRO 5000 72GB Blackwell, driver 580.126.09, Ubuntu 24.04 |
| 환경 | Python3.12.3, torch2.15.0+cu132, transformers4.57.6, peft0.21.2 (프로젝트 pin 그대로, uv venv `.venv-cuda`) |
| 코드 | main `9971768`, dirty=false. 서버 경로 `~/workspaces/clip-adstyle-train` (기존 `clip-adstyle` 폴더는 미변경) |
| CLIP | 서버 기존 HF cache revision `3d74acf9…0268`, weights SHA `a6308213…576f` (문서 값과 일치, 다운로드 없음) |
| 캡션 | `bg60k_4_9_full_v2.jsonl` SHA `43c58eb8…683c` (로컬과 동일) |
| categories | `bg60k_info.txt`(TAB 구분, 63,293줄)에서 12,658 ID 추출 → normalized JSON. 누락0 |
| Manifest/import/split | 12,658 valid, 제외0. split **10,126 / 1,266 / 1,266**, 12,324 groups (seed42; 팀원 기록과 동일 재현) |
| preflight | PASS, errors0/blockers0 (`results/clip-pilot-20261112/full-ready.json`) |
| 학습 선택 | train 내부 whole group 2,000장, selection SHA `5cbebeef…c6a` |

## 학습

설정: fp16, batch16 × accum2, AdamW lr1e-4 wd0.01, epochs3 / max-steps150, LoRA r4 α8 (vision q/v, 147,456 params), baseline symmetric InfoNCE, seed42.

| epoch | step | val loss (1,266) |
|---|---|---|
| 0 | 63 | 1.700 |
| 1 | 126 | **1.218** (best_checkpoint, epoch 완료 기준) |
| 2 (부분) | 150 | 1.155 (max-steps에서 종료, epoch 미완료) |

학습 루프 87초, 전체 wall 3분28초(데이터 검증 포함), peak VRAM 1.11GB, 캡션 truncation 0. val loss가 아직 하강 중이라 **수렴하지 않았다**. adapter SHA(step126) `14f4ef73…33ea`.

## Proxy 검색 지표 (Qwen 캡션 ↔ 이미지, held-out)

| split | 모델 | T→I R@1 | R@5 | R@10 | MedR | I→T R@5 |
|---|---|---|---|---|---|---|
| test 1,266 | base | 0.100 | 0.196 | 0.252 | 77 | 0.215 |
| test | LoRA step126 | 0.242 | 0.474 | 0.577 | 6 | 0.457 |
| test | LoRA step150 | 0.242 | 0.483 | 0.598 | 6 | 0.472 |
| val 1,266 | base | 0.088 | 0.189 | 0.258 | 66.5 | 0.221 |
| val | LoRA step126 | 0.253 | 0.484 | 0.584 | 6 | 0.474 |
| val | LoRA step150 | 0.273 | 0.495 | 0.610 | 6 | 0.487 |

양성/음성 평균 cosine: base 0.249/0.192 → LoRA150 0.294/0.123. 공식 `build_gallery` test 인덱스(base, LoRA126)의 학습/갤러리 누수 검사 PASS. 샘플 질의 "Soft warm light, pale stone surface, minimal composition" Top-5: LoRA는 베이지/석재/콘크리트 위주, base는 쿨그레이·보라 조명 혼재 (`query-*.json`).

**해석 한계:** 학습 목표와 평가가 같은 Qwen 캡션 분포이므로 이 개선은 "Qwen 스타일 문장에 이미지 정렬"을 보여줄 뿐 사람이 느끼는 스타일 검색 품질 향상을 증명하지 않는다. 사람 QC100 판정·40~60 human query 평가는 여전히 NOT_DONE/BLOCKED.

## 다음 판단 근거

- val loss·proxy 모두 step126→150에서 계속 개선 → 2,000장/150step은 underfit. 같은 데이터로 step 연장 또는 데이터 확대(train 10,126 전체 등) 여지가 있다.
- VRAM 1.1GB/72GB로 batch 확대(in-batch negatives 증가) 여유가 크다. 현재 accumulation은 negative pool을 늘리지 않는다.
- 데이터 추가 결정 전 human query 소규모 평가가 있으면 proxy와의 괴리를 확인할 수 있다.

## 산출물

로컬 `results/clip-pilot-20261112/` (prep/train 로그, proxy-eval.json, proxy_eval.py, 환경, GPU 사용 로그), `results/clip/qwen-main-pilot-001/` (run.json, events.jsonl, best_checkpoint.json, checkpoint-000126/150). 서버에는 전체 150개 checkpoint와 `indexes/qwen-pilot-001-{base,lora126}-test`가 있다. 비용은 기록되지 않음(cost_usd null).
