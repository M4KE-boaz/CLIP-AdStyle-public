# Qwen3-VL 배경 스타일 캡셔닝 런북 (bg60k-style-v2)

> **main에서 쓰는 법 (2026-11-20 정리).** 이 런북은 `feat/qwen-captioning` 브랜치에서 실제 캡션을 만들 때의 기록이다. main에는 그 캡셔너가 학습용 캡션 계약(`adstyle.caption`)과 분리된 `adstyle.caption_v2` 패키지로 들어 있다. 실행 스크립트는 `scripts/generate_captions_v2.py`, `scripts/validate_captions_v2.py`이고, 보조 도구(`select_pilot`, `qwen_format_ab`, `caption_report`, `export_caption_pairs`, `generate_sentence_captions`, `compare_caption_formats`)는 이름 그대로다. 테스트는 `tests/test_caption_v2.py`, `tests/test_caption_tools.py`.
> - 2절의 manifest 생성 명령은 당시 브랜치 코드 기준이다. main에서 학습용 manifest·split을 만들 때는 `scripts/import_qwen_data.py` 경로([QWEN_DELIVERY_READINESS](QWEN_DELIVERY_READINESS.md))를 따른다.
> - 캡셔닝 GPU 환경(아래 transformers 5.x)은 CLIP 학습·데모 환경(transformers 4.57.6)과 별개다. venv를 따로 만든다.

BG60K `imgs_4` + `imgs_9` 이미지에 대해 frozen `Qwen/Qwen3-VL-4B-Instruct`로 5필드 배경 스타일 pseudo-label을 만든다. 모든 명령은 **저장소 루트**에서 실행하며 경로는 루트 기준 상대경로다. `data/`·`results/`는 `.gitignore` 대상이라 Git clone으로는 받을 수 없다. 데이터와 캡션 JSONL은 별도 채널로 전달한다.

## 0. 계약 요약

- Qwen 생성 필드(정확히 5개): `palette`, `lighting`, `background`, `composition`, `style_caption_en`.
- Python이 기록: `schema_version="bg60k-style-v2"`, `image_id`(확장자 없는 문자열, 예 `"4"`), `is_mock`, `model_id`, `model_revision`(40자 commit), `caption_prompt_version="background-style-v2"`, `timestamp`, `status`, `error_reason`.
- manifest는 `schema_version="2.0.0"`. `image_id`로 캡션과 조인한다.
- v1(7필드, `bg60k/<stem>`) 파일은 거부된다. 덮어쓰거나 섞지 않는다.
- CLIP 학습에는 `scripts/export_caption_pairs.py` 출력만 사용한다(실제 ∧ valid ∧ manifest에 있음 ∧ 이미지 존재).

## 1. macOS / CPU 검사 (모델 없음)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r constraints/cpu-tested.txt
mkdir -p results/setup
.venv/bin/python -m pytest -q
.venv/bin/python scripts/validate_setup.py
.venv/bin/python scripts/smoke_data.py          # 합성 ZIP→manifest→mock 캡션→재개→검증→split
```

## 2. GPU 서버 환경 (검증: RTX PRO 5000 72GB Blackwell, driver 580.126.09, CUDA 13.0)

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python "torch==2.14.1" "torchvision==0.29.1" --index-url https://download.pytorch.org/whl/cu130
uv pip install -p .venv/bin/python "transformers==5.22.2" accelerate pillow numpy pyyaml pytest "huggingface_hub[hf_xet]"
mkdir -p results/setup && .venv/bin/python -m pytest -q
```

`torchvision`이 없으면 `Qwen3VLVideoProcessor requires the Torchvision library` 오류로 모델 로딩이 실패한다(실제로 겪음).

### 모델 다운로드와 리비전 고정 (약 8.9 GB)

```bash
REV=ebb281ec70b05090aa6165b016eac8ec08e71b17   # 2026-11-12 기준 main
.venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-VL-4B-Instruct', revision='$REV'))"
```

캡셔너는 `local_files_only=True` + 고정 `--revision` + `--allow-real`로만 실제 모델을 쓴다. 네트워크 fallback은 없다. 실행 시 `HF_HUB_OFFLINE=1`을 권장한다.

## 3. 데이터 배치와 manifest

```text
data/raw/bg60k/bg60k_imgs_4.zip
data/raw/bg60k/bg60k_imgs_9.zip
data/raw/bg60k/bg60k_info.txt     # JD 클라우드 배포본. 한 줄에 `<n>.png<TAB><category>`, 63,293줄
data/raw/bg60k/bgpair_info.txt    # 같은 배포본의 쌍 정보(800줄). 현재 파이프라인에서는 쓰지 않음
```

```bash
.venv/bin/python scripts/inspect_bg60k.py --images data/raw/bg60k/bg60k_imgs_4.zip --images data/raw/bg60k/bg60k_imgs_9.zip \
  --output results/qwen/bg60k_4_9_archive_audit.json
.venv/bin/python scripts/build_manifest.py \
  --images data/raw/bg60k/bg60k_imgs_4.zip --images data/raw/bg60k/bg60k_imgs_9.zip \
  [--metadata data/raw/bg60k/bg60k_info.txt --metadata-format bg60k_txt] \
  --output data/manifests/bg60k_4_9_manifest_v2.jsonl --extract-dir data/raw/bg60k/extracted
```

`build_manifest`는 valid 이미지를 `data/raw/bg60k/extracted/`에 추출하고(기존 파일은 덮어쓰지 않음) SHA-256, pHash, 중복 그룹을 기록한다. 보고서는 `<manifest>.report.json`에 생긴다. `bg60k_info.txt`가 없으면 `category=null`이다.

## 4. 단계별 실행

```bash
REV=ebb281ec70b05090aa6165b016eac8ec08e71b17
export HF_HUB_OFFLINE=1
# 4-1. 5장 smoke
.venv/bin/python scripts/generate_captions_v2.py --manifest data/manifests/bg60k_4_9_manifest_v2.jsonl \
  --output results/qwen/smoke/smoke5.jsonl --allow-real --revision $REV --limit 5 --batch-size 1
# 4-2. 10장 형식 A/B (문장만 vs 5필드, batch 1)
.venv/bin/python scripts/select_pilot.py --manifest data/manifests/bg60k_4_9_manifest_v2.jsonl \
  --output data/manifests/bg60k_4_9_ab10_v2.jsonl --per-archive 5 --seed 7
.venv/bin/python scripts/qwen_format_ab.py --manifest data/manifests/bg60k_4_9_ab10_v2.jsonl \
  --output-dir results/qwen/ab --revision $REV --allow-real
# 4-3. 50장 파일럿 (4번 25 + 9번 25; A/B 이미지 제외)
.venv/bin/python scripts/select_pilot.py --manifest data/manifests/bg60k_4_9_manifest_v2.jsonl \
  --output data/manifests/bg60k_4_9_pilot50_manifest_v2.jsonl --per-archive 25 --seed 42 \
  --exclude-manifest data/manifests/bg60k_4_9_ab10_v2.jsonl
.venv/bin/python scripts/generate_captions_v2.py --manifest data/manifests/bg60k_4_9_pilot50_manifest_v2.jsonl \
  --output data/captions/bg60k_4_9_pilot50_v2.jsonl --allow-real --revision $REV --limit 50 --batch-size 25
.venv/bin/python scripts/caption_report.py --manifest data/manifests/bg60k_4_9_pilot50_manifest_v2.jsonl \
  --captions data/captions/bg60k_4_9_pilot50_v2.jsonl \
  --run-report data/captions/bg60k_4_9_pilot50_v2.jsonl.report.json \
  --metrics-output results/qwen/qwen_pilot_metrics.json --failures-output results/qwen/qwen_pilot_failures.jsonl \
  --gallery results/qwen/qwen_pilot_gallery.html --review-csv data/eval/qwen_pilot_review.csv \
  --contact-sheets results/qwen/pilot_sheets --clip-tokenizer openai/clip-vit-base-patch32
# 4-4. 전체 (승인 후에만)
nohup .venv/bin/python scripts/generate_captions_v2.py --manifest data/manifests/bg60k_4_9_manifest_v2.jsonl \
  --output data/captions/bg60k_4_9_full_v2.jsonl --allow-real --revision $REV \
  --limit 20000 --allow-bulk --batch-size 32 --progress-every 20 > results/qwen/full_run.log 2>&1 &
```

## 5. 재개·오류 복구

- 같은 명령을 다시 실행하면 valid 레코드는 건너뛰고 error 레코드만 다시 시도해 원자적으로 교체한다.
- manifest 해시, 모델 revision, 프롬프트 버전, 스키마, mock 여부가 바뀌면 재개를 거부한다. 새 출력 경로를 쓴다.
- 비정상 종료로 마지막 줄이 잘렸으면 `--repair-tail`을 쓴다(원본은 `.tail-*.bak`으로 백업).
- `<output>.lock`이 남아 있으면 다른 writer가 없는지 확인한 뒤 직접 지운다.
- 시도 단위 오류 이력: `<output>.errors.jsonl`. 연속 20장 실패 시 실행이 중단된다(환경 오류가 전 데이터에 에러로 기록되는 것을 막음). 모델/환경 로딩 오류는 레코드를 쓰기 전에 중단된다.
- 검증: `.venv/bin/python scripts/validate_captions_v2.py --input <captions.jsonl>`.

## 6. 학습용 내보내기

```bash
.venv/bin/python scripts/export_caption_pairs.py --manifest data/manifests/bg60k_4_9_manifest_v2.jsonl \
  --captions data/captions/bg60k_4_9_full_v2.jsonl --output data/captions/bg60k_4_9_full_v2.trainable.jsonl
```

## 7. 성능 메모 (실측, 같은 40장, RTX PRO 5000)

| batch | s/이미지(평균, amortized) | 생성 토큰 평균 | 최대 VRAM |
|---|---|---|---|
| 1 | 1.29 | 89 | 8.6 GiB |
| 16 | 0.22 | 90 | 12.0 GiB |
| 32 | 0.19 | 91 | 15.6 GiB |

배치 결과는 batch 1 결과와 사실상 같은 문장이다(bf16 비결정성으로 일부 단어 차이). 이미지 800×800은 약 625 visual token, 입력 약 860 token.

## 8. 형식 A/B 결과 (2026-11-12, 같은 10장: imgs_4 5 + imgs_9 5, batch 1, greedy)

| 방식 | 형식 성공 | s/이미지 평균 | 생성 토큰 | 문장 단어 수 |
|---|---|---|---|---|
| A 문장만 (`sentence`) | 10/10 | 0.45 | 30 | 24.6 |
| B 5필드 (`fields`, 계약) | 10/10 | 1.25 | 92 | 21.1 |
| B' 5필드, 문장 먼저 (`fields_caption_first`) | 10/10 | 1.29 | 95 | 18.0 |

육안 비교: A의 문장이 B의 `style_caption_en`보다 구체적이고(예: 연기 같은 보라 배경, 타일 바닥과 쇠공, 주방 디테일) 제품 명사 노출이 적었다(B: "four bottles", "white device", "tall appliance", "white suitcase"). 원인 추정: B는 4개 속성을 먼저 쓴 뒤 마지막 문장을 요약형으로 짧게 쓴다. 키 순서를 바꾼 B'는 더 짧고 일반적이라 채택하지 않았다. **5필드 저장 계약은 유지**하고, 비교용으로 문장만 생성한 보조 파일을 별도로 만든다:

```bash
.venv/bin/python scripts/generate_sentence_captions.py --manifest data/manifests/bg60k_4_9_manifest_v2.jsonl \
  --output data/captions/bg60k_4_9_full_sentence_only_v1.jsonl --revision $REV --allow-real --batch-size 32
```

이 보조 파일은 `bg60k-style-sentence-v1` 스키마이며 v2 검증기·export 대상이 아니다. CLIP 담당자가 `image_id`로 조인해 `style_caption_en` 후보로 비교할 수 있다.

## 9. 실행 결과 (2026-11-12, REAL)

| 단계 | 상태 | 결과 |
|---|---|---|
| 아카이브 감사 | REAL | imgs_4 6,329 + imgs_9 6,329 = 12,658 PNG, CRC/경로 정상, ID 끝자리 규칙 100%, 교차 중복 ID 없음 |
| manifest | REAL | 12,658 valid, pHash 그룹 12,324개. 2026-11-12에 `bg60k_info.txt`로 다시 만들어 category 12,658/12,658 채움(1,428종). category 외 필드는 이전 판과 동일함을 확인. 이전 판은 `bg60k_4_9_manifest_v2_nocat.jsonl`로 보존 |
| 5장 smoke | REAL | 5/5 JSON 성공, 1.29 s/장, 8.6 GiB |
| 10장 A/B | REAL | §8 |
| 50장 파일럿 (25+25) | REAL | JSON 50/50, 0.17 s/장. AI 육안 검수(사람 검수 아님): 배경 적절 48/50, 명시적 제품 노출 6/50, 약한 노출 4/50, 경미한 환각 2/50, 승인 42/50 |
| 전체 5필드 | REAL | 12,658/12,658 valid, 실패 0(첫 시도 JSON 잘림 3건은 재시도 성공), 1,996 s, 0.158 s/장, 최대 15.6 GiB |
| 전체 문장만 (보조) | REAL | 12,658/12,658 valid, 1,191 s, 0.094 s/장 |

품질 메모 (전체):
- 5필드 `style_caption_en`: 단어 수 중앙값 20(13~30), 20~35단어 범위 6,735/12,658. CLIP 토큰 최대 37(77 초과 0). 같은 문장을 공유하는 이미지 563장(4.4%): 235개 문장 중 136개는 같은 pHash 그룹(근접 중복 이미지)이고 나머지는 단색 배경 등 실제로 스타일이 같은 경우다. "A minimalist…"로 시작하는 문장이 2,621개(21%)로 표현이 단조로운 편이다.
- 문장만 생성(보조): 단어 수 중앙값 24(17~38), CLIP 토큰 최대 45. 8,891개(70%)가 "The product rests…"로 시작하고, 중복 문장 이미지가 925장으로 더 많다. A/B에서 보인 구체성 장점과 이 템플릿화 단점을 함께 고려해야 한다.

재현성 주의: `build_manifest`의 추출 경로는 `<zip stem>-<ZIP 절대경로 sha256 앞 8자리>`를 포함한다. 그래서 다른 머신에서 다시 만들면 `image_path` 폴더명이 달라질 수 있다. 서버 기준 경로는 `data/raw/bg60k/extracted/images/bg60k_imgs_{4,9}-*/...`이다. 조인은 항상 `image_id`로 한다.

5필드와 문장 전용의 정량·육안 비교는 [CAPTION_FORMAT_COMPARISON.md](CAPTION_FORMAT_COMPARISON.md)에 있다.

전달 파일 해시: `results/qwen/DELIVERABLES.sha256`.
