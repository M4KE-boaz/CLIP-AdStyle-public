# ExecPlan — 4주 실행 계획

시작일 2026-11-10, 최종 검증 2026-11-12 (Asia/Seoul). 이 문서는 살아있는 계획이다. 각 단계의 코드·계약 변경 후 상태와 명령/출력 근거를 갱신한다. 현재 세션은 Default Mode이므로 문서 기반으로 계획한다. 원본 단계는 [PROMPTS](PROMPTS.md)를 참조한다.

## 진행 및 담당

- Phase 0: COMPLETE. 중단 당시 남은 PLANS/계약/환경/설정/검증을 보완하고 네 스킬 발견·형식 검사를 통과했다.
- Phase 1: CPU_MOCK COMPLETE. 56개 전체 테스트, 40장 CLI E2E 통과. 실제 BG60K/Qwen은 BLOCKED (raw imgs_4는 있으나 검수된 실캡션·학습 split/가중치·GPU 승인 미준비).
- Phase 2: CPU 구현/검증 COMPLETE. 실제 사용자 가방 사진 rembg CPU 처리 및 mock A/B 통과. SD/IP-Adapter GPU 실행은 NOT_TESTED.
- Phase 3: CPU_MOCK 구현/검증 COMPLETE. 실제 pretrained CLIP 학습은 NOT_RUN, 인간 relevance 성능 평가는 BLOCKED.
- Phase 4: CPU_MOCK 로컬 Gradio 통합 COMPLETE. 실제 사용자 제품 rembg 및 기존 mock adapter/index 브라우저 E2E PASS. 실 pretrained 검색/SD/IP는 BLOCKED.
- Phase 5: NOT_RUN. 이번 작업에서 자동 시작하지 않는다.
- A 데이터/Qwen(1주), B CLIP/LoRA·검색평가(2~3주), C 생성 smoke·제품보존(1~2주), D 통합 UI·실험·검증(3~4주). C의 기술 위험을 일찍 확인하되 실행은 Phase별 승인 범위를 따른다.
- 병렬 작업은 파일 소유권 분리: ingestion/mask, caption, split/smoke, 공통 문서/검증. 한 GPU에는 대형 모델을 순차 배치한다.

## Phase 0 — 규칙·계약·Skills

목적: 서로 다른 모듈을 독립 구현할 인터페이스와 재현 기준을 만든다. 선행 조건: 현재 저장소와 Prompt 0.
파일: 루트 문서 4개, docs 5개, `.agents/skills/` 4개, configs 5개, pyproject, setup 검증.
최소 테스트: 필수 경로·YAML frontmatter·Markdown 링크·안전 config, Git 공백 검사. 완료 기준: 누락 없음, 네 스킬 실제 발견, 검증 근거 기록. 실패 시: 모델 구현 전에 계약/링크를 고친다.

```bash
.venv/bin/python scripts/validate_setup.py
.venv/bin/python -m pytest tests/test_setup.py -q
git diff --check
```

## Phase 1 — 데이터 (CPU 완료)

목적: audit → manifest → mask QC → frozen Qwen/CPU mock caption → 검증 → grouped split.
선행 조건: 계약 v1, CPU 의존성. 실물 실행은 허가된 ZIP/metadata 포맷 검토·라이선스·모델 호환성 추가 필요.
파일: `src/adstyle/data/{inspect_archives,build_manifest,masks,split}.py`, `src/adstyle/caption/{schema,qwen_captioner,validate}.py`, 해당 scripts와 tests.
최소 테스트: 손상 ZIP/PNG, 경로 traversal/ID 충돌, 누락 metadata, 마스크 반전/크기, caption resume/retry/타입/빈 값, mock 배제, duplicate group 누수.
완료 기준: 40장 CPU 합성 E2E와 row-count, 샘플 JSONL·QC CSV·재현 명령. 실물 부재는 CPU 완료와 분리한다.
Plan B: 실물 없이 합성 fixture로 구현, 실제 bg60k_info parser와 Qwen 실행은 BLOCKED; 임의 포맷/출력을 실제로 가장하지 않는다.

```bash
.venv/bin/python -m pytest tests/test_data.py tests/test_caption.py tests/test_split.py -q
.venv/bin/python scripts/smoke_data.py
```

## Phase 2 — 생성 조기 smoke (CPU 완료 / 실생성 NOT_TESTED)

목적: 제품 보존과 SD1.5/IP-Adapter 연결의 기술 위험 확인. 선행: Phase 0 계약, 합성 이미지; real은 승인·로컬 weights·호환성 증거.
계획 파일: `src/adstyle/generation/{masks,composite,sd_inpaint,ip_adapter,pipeline}.py`, `scripts/generation_smoke.py`, `docs/GENERATION_COMPATIBILITY.md`.
최소 테스트: mask polarity, 배치/EXIF/RGBA, 불투명 제품 픽셀 보존, mock backend/fallback 표시.
완료: CPU 테스트와 실모델 GO/NO-GO/NOT_TESTED 분리. Plan B: 명시적 text-only 또는 검색 전용 MVP. reference 실패를 성공으로 바꾸지 않는다.
재현 명령: `.venv/bin/python scripts/generation_smoke.py --dry-run`. 실제 제품/로컬 rembg 옵션은 [GENERATION_COMPATIBILITY](docs/GENERATION_COMPATIBILITY.md).

## Phase 3 — LoRA·검색·독립 평가 (CPU 완료 / real NOT_RUN)

목적: 학습 가능한 검색 MVP. 선행: Phase 1 valid real pairs·group split; 실제 성능 평가는 human labels 필요.
계획 파일: `src/adstyle/clip/{dataset,model,losses,trainer}.py`, `src/adstyle/search/{embed_gallery,retrieve}.py`, `src/adstyle/evaluation/retrieval.py`; train/build_gallery/search_styles/make_eval_pool/evaluate_retrieval CLI.
최소 테스트: frozen base/text, vision q/v LoRA 한 step, finite loss, false negatives, 4-vector cosine, index 순서/revision, 손계산 P@5/nDCG@5.
완료: CPU smoke와 승인된 실제 파일럿/adapter/재색인/평가를 별도 증거로 기록. Plan B: base 검색으로 통합을 점검하되 fine-tuning 미완료를 명시; 사람 라벨 없으면 평가 BLOCKED.
재현: `.venv/bin/python scripts/smoke_clip.py`. 개별 CLI·승인 후 NVIDIA 파일럿·resume·평가 명령은 [RETRIEVAL_PIPELINE](docs/RETRIEVAL_PIPELINE.md). 실제 valid train 1.5K~3K와 별도 GPU 승인이 없으면 pilot을 실행하지 않는다.

## Phase 4 — Gradio 통합 (CPU/브라우저 완료)

목적: upload → Top-5 → 선택 → 생성 → 재합성 → 저장. 선행: 모듈 API와 index/model 존재 여부 처리.
계획 파일: `app.py`, `scripts/demo_smoke.py`, integration tests. app는 서비스 함수만 호출하며 학습 모듈에 직접 의존하지 않는다.
최소 테스트: CPU mock 전체 흐름, 실제 gallery 파일, revision mismatch, seed, 빈 질의, 이미지 비율·오류 안내.
완료: 검색/생성 버튼 분리, REAL/CPU_MOCK/BLOCKED 표시, reference 조건 사용 가능 여부 표시. Plan B: 검색 전용 시연.
실행: `.venv/bin/python app.py --mock`, `.venv/bin/python scripts/demo_smoke.py`. 모델 config·준비 목록·실제 브라우저 검사와 담당 API 경계는 [LOCAL_DEMO](docs/LOCAL_DEMO.md).

## Phase 5 — 재현성·발표 증거 (NOT_RUN)

목적: 누수/연결 오류/허위 완료를 독립 검토. 선행: 실제 구현 및 실행 산출물.
계획 파일: `results/final_verification.md`, `results/experiments/`, `results/failure_cases.md`, `docs/TEAM_HANDOFF.md`.
최소 검사: pytest, 설정한 linter, import/build, data/clip/demo smoke, diff; human-heldout Base vs LoRA 및 생성 G0/G1/G2 통제 비교.
완료: 요구별 PASS/FAIL/NOT_RUN/BLOCKED와 근거. Plan B: 가능한 범위를 축소해 미검증 항목을 공개. 미실행 실험 수치를 만들지 않는다.
예정 공통 명령: `.venv/bin/python -m pytest -q`, `git diff --check`; GPU 명령은 별도 승인된 실험만 기록한다.

## 실행 근거

- 최초 setup 실패: `results/setup/tdd-red.txt` — validator 미존재로 1 failed. 이 실패는 재개 전 실제 실행 기록이다.
- 최종 결과는 SETUP_VERIFICATION(문서 삭제됨 · git 기록 참조), [DATA_PIPELINE](docs/DATA_PIPELINE.md)에 기록한다.

### 2026-11-11 완료 기록

- `.venv/bin/python -m pytest -q`: **56 passed**; `results/setup/pytest-final.txt`.
- `.venv/bin/python scripts/validate_setup.py`: PASS; 4 Skills/로컬 링크/config invariants.
- `.venv/bin/python -m pip check`: PASS; editable package build/install 성공.
- 내장 skill-creator quick_validate: 네 스킬 모두 `Skill is valid!`.
- `git diff --check`: PASS; 신규 파일 공백 검사 PASS; 원본 prompts/.gitkeep 23개 bytes 비교 보존 확인.
- CPU smoke: 40 manifest, 40 mock captions, 40 groups, train/val/test 32/4/4. resume 40 skip/0 write.
- 마스크 QC 재실행의 사람 판정 덮어쓰기 및 sidecar 입력 충돌을 실패 테스트로 재현하고 수정했다.
- 전체 명령/출력 로그: `results/setup/verification.json`. 대량 다운로드/GPU/학습/생성/외부 업로드 없음.
- 남은 선행 조건: 실물 ZIP·원본 metadata 샘플·허가 확인, Qwen 로컬 revision/호환 환경·별도 실행 승인. 다음 Phase는 요청 전 NOT_RUN.

### Phase 2 완료 기록 (2026-11-11)

- generation masks/composite/SD/IP/pipeline 및 smoke CLI 구현, 외부 모델 자동 다운로드 없음.
- 사용자 `data/demo/product_test.png`: 실제 CPU rembg; BG60K imgs_4/30224.png는 실제 참조 파일 입력에만 사용.
- `results/generation/20261111T104727Z-6bfe3596/report.json`: CPU PASS, A/B diffusion은 CPU_MOCK, 실제 모델 판정 NOT_TESTED.
- 불투명 내부 48,187 픽셀 최대 차이 0; alpha 254 회귀 수정 포함 전체 75 passed/1 skipped.
- GPU/대형 SD·IP 가중치 다운로드/CLIP 학습/전체 캡셔닝 없음. CPU rembg용 4.57MB u2netp와 CPU 패키지만 준비했다.
- 실생성 조건: 승인된 Linux CUDA 환경, 검증한 Torch/Diffusers/Transformers 조합, 로컬 SD/IP weights 및 revision. 미준비 상태를 성공으로 대체하지 않는다.

### Phase 3 완료 기록 (2026-11-11)

- `clip-lora-retrieval`/`retrieval-evaluation` 적용. 기존 모듈과 원본 prompts를 유지하며 CPU 모듈·6 CLI·smoke·환경/평가 문서를 구현했다.
- RED 근거: `results/clip/tdd-red.txt`(모듈 미구현), `leakage-version-red.txt`(adapter training identity 누수/지원하지 않는 checkpoint version), `partial-epoch-red.txt`(중간 중단에서 early-stop 상태 진행). 최소 수정 후 회귀 통과.
- 전체 `.venv/bin/python -m pytest -q`: **92 passed, 1 skipped**. skip은 Diffusers 미설치로 생성 mask 실환경 probe NOT_TESTED. `results/clip/pytest-final.txt`.
- `scripts/smoke_clip.py --output results/clip/phase3-verified`: **CPU_MOCK PASS**, 20장=12/2/6, trainable vision LoRA 512/67,649, 한 optimizer step, frozen base/text 불변·finite gradients·512D norm·adapter 재로드·held-out 재색인·검색·toy 지표. `results/clip/phase3-verified/report.json`.
- checkpoint: `results/clip/phase3-verified/training/checkpoint-000001/adapter`. mock seed42, AdamW lr1e-4/weight_decay.01, batch4/accum1/fp32. 프로세스 peak RSS 347.5 MiB; 본체 E2E 0.323초(패키지 import 시간 제외), CUDA VRAM 미측정. 실모델 속도/메모리 추정치로 사용하지 않는다.
- 실제 CLI 11회 CPU 호출 통과: dry-run, 1-step train, resume, base/LoRA gallery, 양쪽 query, 50 human blank templates, blinded pool, toy labels 평가, unjudged pool BLOCKED/null 확인. 정확한 명령/출력은 `results/clip/phase3-verified/cli-verification.json`.
- setup validator/4 Skills/로컬 문서 링크·config invariants PASS, pip check PASS, git diff whitespace PASS. 환경: Python3.13.2, Torch2.15.0, Transformers4.57.6, PEFT0.21.2 (Mac arm64 CPU).
- `results/retrieval_metrics.json`은 미실행 null 예시, synthetic 수치는 별도 toy_metrics.json. 실제 human labels/질의·학습·성능 개선을 주장하지 않는다.
- 다음 선행 조건: raw BG60K 감사/영어 배경 Qwen captions 사람 QC/누수 없는 real pilot split, 승인받아 확보한 CLIP snapshot/processor/revision, NVIDIA CUDA 환경·GPU 승인, 40~60 인간 질의·독립 relevance 판정. 현재 가중치 다운로드·real train·GPU·전체 캡셔닝 없음. Phase 4/5는 시작하지 않는다.

### Phase 4 완료 기록 (2026-11-12, Asia/Seoul)

- `clip-lora-retrieval`/`reference-ad-generation` 적용. 기존 공개 검색/생성 API signature를 유지하고 `DemoService` 및 Gradio `app.py`로 연결했다. UI는 trainer를 호출하지 않는다. B에는 캐시 해제 API만 추가했다.
- `scripts/demo_smoke.py --browser --product data/demo/product_test.png --clip-run results/clip/phase3-verified --output results/demo/phase4-adapter`: **PASS**. 기존 mock LoRA weights/index를 그대로 로드; 업로드→Top-5→Top-2→reference MOCK wiring→원본 합성→PNG/JSON 다운로드를 실제 Chrome에서 실행했다.
- `results/demo/phase4-adapter/report.json`: synthetic RGBA 및 사용자 제품 사진(CPU rembg) 모두 제품 내부 최대 차이0, 같은 seed/config 결과 bytes 동일. 브라우저 JS 오류0, 금지 파일 route403, 빈 query 안내 확인.
- 실제 스냅샷: 같은 run의 `ui-search.png`, `ui-generated.png`, `ui-input-error.png`, `user_product-comparison.png`, `ui-config-snapshot.json`. MOCK 다운로드에는 제품 픽셀을 덮지 않는 별도 배너를 추가했다.
- 실패/수정 기록: `results/demo/tdd-red.txt`(서비스 미구현), `optional-rembg-red.txt`(alpha 제품도 누락된 optional rembg로 실패). Gradio snapshot의 Infinity/callable 직렬화 실패는 초기 smoke 로그에 남기고 문자열 snapshot으로 보정했다.
- `.venv/bin/python -m pytest -q`: **104 passed, 1 skipped**, `results/demo/pytest-final.txt`. skip=기존 Diffusers runtime mask probe. setup validator PASS, pip check PASS, diff whitespace PASS.
- 설치 호환성: 기존 Pillow13 고정/Gradio와 HF hub 제약 충돌을 확인해 Gradio6.17.3/Pillow12.3.0으로 구성했다. Torch2.15.0/Transformers4.57.6/PEFT0.21.2 유지; 별도 `constraints/demo-cpu-tested.txt`. Gradio 내부 Starlette deprecation warning은 기록하되 HTTP 동작은 실제 통과했다.
- 실행 범위: 학습 CLI/실 pretrained 재학습/모델 다운로드/GPU/유료 실행/전체 캡셔닝 없음. 전체 pytest의 기존 synthetic optimizer 계약 검사만 포함했다. Playwright는 이미 설치된 Chrome을 사용했으며 브라우저 바이너리를 받지 않았다.
- real 기능 선행 조건은 LOCAL_DEMO 표에 명시했다. 실제 학습된 adapter/index 및 SD/IP 환경이 없으므로 현재 REAL 검색/생성은 BLOCKED; 임의 mock 대체 성공 없음. Phase 5 및 대규모 실행은 시작하지 않는다.

- 최종 로컬 시연 서버: `127.0.0.1:7860`, `app.py --config results/demo/phase4-adapter/app-config.json --port 7860`. CPU_MOCK 상태로 기존 mock adapter/index를 재사용한다. 서버 로그 `results/demo/app-final.log`; 사용자 요청 없는 외부 공개/실생성 없음.

### 실데이터 수령 준비 완료 (2026-11-12, CPU 범위)

- 목표는 00~04 실제 상태 감사와 수령 전 준비이며 최종 실성능 평가/전체 학습을 수행하지 않는다. Multi-Agent 검토 없음.
- 대상 계약: imgs_4 + imgs_9, 후보12,658. Qwen5필드/bare ID v2 추가; v1 파일/스키마/산출물 보존. 기존 DATA_CONTRACT는 DATA_CONTRACT_V1.md로 보존했다.
- 영향 범위: schema/validator/import/preflight, manifest/split/Dataset, index version reader/writer 및 bounded train-limit 연결. 손실함수/LoRA 구조/학습 알고리즘은 변경하지 않는다.
- 실제 경로의 현재 차단: imgs_9·real captions/manifest/splits·CLIP tokenizer/weights·GPU 승인·human labels. 구현/CPU 검증과 GPU 검증을 REAL_DATA_READINESS 표로 분리했다.

- CPU 전체 검증: **124 passed, 1 skipped** (`results/readiness/pytest-final.txt`). skip은 Diffusers runtime mask probe 미설치; GPU 검증으로 대체하지 않는다. setup validator/pip check/diff whitespace PASS.
- v2 synthetic20 → Dataset → tiny CLIP/PEFT LoRA1-step → 512D gallery → NumPy Top-5/toy evaluation PASS (`results/readiness/clip-v2/report.json`). frozen base/text 불변, trainable512/67,649, seed42, AdamW lr1e-4, CPU fp32, peak RSS383,434,752bytes; pretrained 성능/VRAM 근거가 아니다.
- 같은 adapter/index로 실제 Gradio 브라우저 upload/search/select → MOCK generation → composite/save PASS (`results/readiness/demo-v2/report.json`, `ui-generated.png`); 제품 불투명 픽셀 차이0, seed 재현, browser errors0.
- 실데이터 preflight CLI 실제 실행: synthetic 입력 구조 errors0이나 실제 tokenizer 부재로 BLOCKED/exit2 (`preflight-no-tokenizer.json`). 77-token 검사를 가짜 PASS로 기록하지 않는다.
- RED→수정 근거: `results/readiness/tdd-red.txt`, `tests-contract-red.txt`, `directory-red.txt`, `tokenizer-provenance-red.txt`. v1 source/산출물/원본 prompts 보존. 데이터 버전 전파, 기존 PNG 폴더 입력, pilot train-limit, tokenizer의 선택 파일 checksum 누락 검사를 연결했다.
- 실행 명령/기능별 상태/미준비 목록은 REAL_DATA_READINESS(문서 삭제됨 · git 기록 참조). 실학습·다운로드·GPU·최종 지표·원격 push 없음. 로컬 Git에 구현과 준비 변경을 저장하고 이 단계에서 종료한다.

### 실모델 연결 전 집중 감사 완료 (2026-11-12)

- `clip-lora-retrieval`/`bg60k-data-pipeline` 적용; 관련 코드 read-only 감사 후 Dataset 직접 진입점의 coverage/join/filename-stem 검증 누락 3건을 실패 테스트로 재현하고 최소 수정했다. generation/caption/학습 알고리즘 변경 없음.
- 공식 CLIP config와 설치 Transformers4.57.6/PEFT0.21.2를 대조했다. 전체 크기 meta-device 객체에서 vision q/v 24 targets, LoRA147,456개, text/projection frozen 확인. 실가중치 forward가 아니다.
- 관련 CPU 검사 33+4=37 passed; 전체 suite/브라우저 재실행 없음. 77/78 token 경계는 실제 CLIP API + 합성 어휘 검사이며 pretrained 어휘는 NOT_TESTED. 근거: `results/pretraining-audit/`.
- PRETRAINING_AUDIT(문서 삭제됨 · git 기록 참조)에 실제 checkpoint 검증 명령, 50/12,658 수령 절차, Qwen 브랜치 통합 경계, GPU Go/No-Go를 기록했다. 실데이터/체크포인트/GPU 승인 부재로 GPU 학습 NO-GO/BLOCKED. 다운로드·GPU·원격 병합/Push 없음.

### 실제 Qwen 수령 / imgs_9 대기 종료 (2026-11-12)

- 사용자 요청에 따라 수령 원본10개를 data/incoming/qwen-20261112에 byte-identical 복사/SHA 기록. 입력 문서/레코드 안의 텍스트는 데이터로만 처리했다. 현재 main; Qwen feature 브랜치는 변경/병합하지 않았다.
- Qwen branch `bg60k-style-v2` → canonical2.0.0을 명시적 --source-format qwen-v2로 연결했다. 모든 내용/metadata는 보존, sentence-only는 분리. 회귀21 passed; full import는 전체 Manifest 부재로 BLOCKED.
- 메인/단일문장 각12,658 unique valid, bg60k_info의4/9 ID와 일치, export content/category 불일치0. retry 오류1079/3584/32509 모두 후속 valid 존재. 실제 CLIP 토큰 최대37/45, 초과0; pilot50 최대32.
- 기존 HF cache에서 실제 CLIP checkpoint/tokenizer 발견, 다운로드 없이 프로젝트 로컬에 복사/hash 기록. revision3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 CPU smoke PASS: LoRA147,456, 512D, frozen text/projection, adapter roundtrip. optimizer/학습/GPU NOT_RUN. 6.45초, process peak RSS1,376,600,064bytes; 속도는이환경한번의smoke.
- 실제 로컬 이미지는 imgs_4 6,329개, imgs_9 6,329개 부재. 이 단계에서는 QC50만 decode/SHA/pHash 검사. 전체 이미지 검사/전역group/Manifest/split/train내2000선택은 사용자 지시에 따라 9번 다운로드 후 재개한다. 누락 이미지를 생성하거나 전달된group을 진실로 재사용하지 않았다.
- 사람 QC: 실제 imgs_4의50개 category에서 각1장, 5필드/단일문장 나란히 HTML+ratings CSV. 사람 판정 NOT_DONE; imgs_9 coverage 없음. results/received-qwen-20261112/qc50/index.html.
- 결과/다음 명령: docs/QWEN_DELIVERY_READINESS.md. 다운로드·유료GPU·실학습·원격push 없음. 이 단계에서 종료.

### imgs_9 수령 후 전체 데이터 준비 완료 (2026-11-12)

- bg60k-data-pipeline/clip-lora-retrieval 적용. 기존 코드/명령으로 imgs_4+9 각각6329, 전체12658을 decode/EXIF/SHA/pHash 검증하고 full Manifest 생성. 제외/ID충돌/metadata누락0.
- source-format qwen-v2로 전체 캡션 import; 구조화 필드/원본/단일문장 비교 보존. 최종 preflight PASS: errors0/blockers0, 실제 tokenizer 최대37/77, 초과0.
- 전역12324groups, 다중258groups, 최대15장, cross-bundle131groups, 동일SHA 중복120groups. seed42 고정 train10126/val1266/test1266, group/SHA split 누수0.
- 실제 Dataset으로 train 내부 2000장/1949 whole groups 선택, heldout교차0, 재선택동일, split파일hash불변. 모델/Trainer 로딩 없음. 증거 pilot-selection.json/data hashes.
- 사람 QC100: imgs_4 50+imgs_9 50, 기존 qc50 및판정 보존; 새HTML/ratings CSV/duplicate-group-review.csv 준비. 사람 판단 NOT_DONE.
- 소스 수정 없이 실제 데이터 경로 검증; 기존 pytest/CLIP smoke 재실행 없음. setup/link/문서명령구문/diff 검사. 최종근거 results/received-qwen-20261112/full-data-summary.json, full-ready.json.
- 데이터 준비만 PASS. 실제 GPU환경/AMP/VRAM 및 학습 NOT_RUN, 사람 QC와 GPU 승인 대기. docs/QWEN_DELIVERY_READINESS.md의 고정데이터/seed/2000 limit 명령만 승인 후 실행; 전체학습/캡셔닝/다운로드/Push 없음. 여기서 종료.

### 실제 CLIP Vision LoRA 파일럿 001 완료 (2026-11-12)

- 사용자 요청으로 GPU 서버(RTX PRO 5000 72GB)에서 QWEN_DELIVERY_READINESS 고정 명령 실행. Manifest/import/split/preflight 재현 PASS(10,126/1,266/1,266, 팀원 기록과 동일).
- train 2,000(whole group) fp16 b16×a2 lr1e-4 150step: **REAL**, val loss 1.700→1.218(best step126)→1.155, peak VRAM1.11GB, 87초. 미수렴.
- Proxy(Qwen 캡션↔이미지) test T→I R@5 base0.196 → LoRA0.474~0.483, MedR77→6. 공식 human 평가 BLOCKED; 사람 QC100 NOT_DONE 상태에서 실행했다. 상세: [CLIP_PILOT_001](docs/CLIP_PILOT_001.md).

### 실제 생성 smoke GO + 한국어 질의 번역 (2026-11-12)

- 사용자 승인으로 GPU 서버에 SD1.5 inpainting `8a4288a7…`, IP-Adapter sd15 + ViT-H encoder `018e4027…`, rembg u2netp를 다운로드했다. diffusers0.39.0 등 실행 환경은 `constraints/generation-cuda-tested.txt`.
- `generation_smoke.py --real` text_only/reference 각 1장: 둘 다 **REAL/GO**, 제품 불투명 픽셀 차이0, peak VRAM 3.2GB/4.5GB. 제품 입력은 BG60K test 이미지 32904를 rembg 처리한 smoke용이며 사용자 제품이 아니다. reference 결과에 참조 이미지 내용(청포도)이 배경으로 옮겨지는 content leakage를 실제 관찰했다.
- 데모(`results/clip-pilot-20261112/demo-lora126.json`, `--gpu-approved`): 검색/text-only/reference/segmentation 모두 READY. 한국어 질의 → 로컬 Qwen 번역 → LoRA 검색 → reference 생성 E2E REAL 확인 (ADR-022). 서버 전체 pytest **134 passed** (diffusers runtime mask probe 포함), setup validator PASS.

### 브랜치 분리 + CPU 데모 문서 (2026-11-12)

- 데모/번역/생성 작업을 `exp/demo-ko-generation` 브랜치로 분리. **main merge 금지** ([BRANCH_POLICY](docs/BRANCH_POLICY.md)).
- GPU 없이 실행: [CPU_DEMO](docs/CPU_DEMO.md). Mac M5 Pro CPU에서 실제 LoRA 검색 REAL(첫 2.4초/이후 0.1초, RSS1.1GB, Top-5 서버와 동일), rembg 0.7초, 앱 기동 확인. 한국어 번역은 서버 CPU-only로 1.0~1.3초/RSS 약 9GB 확인, Mac 번역은 NOT_TESTED. 생성은 CUDA 전용 유지.
- 번역기 장치 선택을 CUDA→MPS(fp16)→CPU(bf16)로 변경해 CPU 메모리를 약 절반으로 줄였다.

### 운영/파이프라인 문서 + 문서 정리 (2026-11-12)

- 켜기/끄기·확인 체크리스트 [DEMO_OPERATIONS](docs/DEMO_OPERATIONS.md), 웹 프론트엔드 구현용 화면·입력·출력·선택지 명세 [APP_PIPELINE](docs/APP_PIPELINE.md) 추가.
- 역할이 끝난 문서 삭제(이 브랜치만): REAL_DATA_READINESS(QWEN_DELIVERY_READINESS로 대체), PRETRAINING_AUDIT(실제 학습 완료), SETUP_VERIFICATION(Phase 0 로그). 실행 안내 링크는 현재 문서로, 과거 기록 링크는 텍스트로 바꾸고 validator 필수 목록에서 제거. v1 import 코드가 남아 있어 DATA_CONTRACT_V1은 유지.
- 데모 앱은 Mac/서버 모두 꺼진 상태로 둔다.

### 전체 train 학습 qwen-full-001 (2026-11-13)

- `exp/clip-full-train` 브랜치: `--max-train-rows`로 실제 학습 행 상한을 명시적으로만 확장(기본 3000 유지, ADR-024). 실패 테스트 → 수정, 로컬 131 passed/1 skipped.
- train 10,126장 전체, 파일럿과 같은 하이퍼파라미터, 10 epoch/3,160 step REAL. val loss 0.965→0.726, 20.5분, peak VRAM 1.11GB.
- Proxy test R@5: base 0.196 / 파일럿 0.483 / 전체 epoch8 0.667 (val 기준 선택). epoch 4 이후 포화. 상세 [CLIP_FULL_001](docs/CLIP_FULL_001.md). 사람 평가 BLOCKED.

### 배치 크기 실험 A/B (2026-11-13)

- 같은 데이터/split/seed/LoRA에서 batch64·lr1e-4(A), batch128·lr2e-4(B), 각 8 epoch REAL. 학습 루프 880초/839초, peak VRAM 1.96GB/3.15GB.
- val R@5 최고 checkpoint 기준 test R@5: batch16 0.667 / A 0.666 / B 0.667 → 배치 효과 없음(ADR-025). 상세 [CLIP_BATCH_001](docs/CLIP_BATCH_001.md).

### LoRA rank 실험 r8/r16 (2026-11-13)

- batch128·lr2e-4·8 epoch에서 rank 8(α16)과 16(α32)으로 REAL 학습. 학습 루프 851초/853초, peak VRAM 3.16GB.
- val R@5 최고 checkpoint 기준 test R@5: r4 0.667 / r8 0.664 / r16 0.681(epoch5). r16이 소폭 좋아 기본 후보로 정함(ADR-026). 상세 [CLIP_RANK_001](docs/CLIP_RANK_001.md).

### 데이터 확대 20k/40k/60k (2026-11-13)

- BG60K imgs_0,1,2,3,5,6,7,8 → manifest 50,638장, Qwen 캡션 50,638장(실패 0, 2시간 14분). val/test 고정, held-out과 겹치는 316개 그룹 제외 → train 60,145장.
- r16·batch128·6 epoch REAL 3회. test R@5: 20k 0.703 / 40k 0.733 / 60k 0.724(val 선택; epoch 2~5는 0.734~0.738). 4만 장 이후 포화(ADR-027). 상세 [CLIP_DATA_001](docs/CLIP_DATA_001.md).
- 데모용 버전별 test index 5개(base, 10k, 20k, 40k, 60k) 생성, `indexes/versions/`.

### 브랜치 금지 해제 + main PR (2026-11-17)

- 프로젝트 소유자 결정으로 `exp/demo-ko-generation` main merge 금지 해제(ADR-030). `exp/clip-full-train`을 이 브랜치에 merge해 PLANS/DECISIONS 충돌을 미리 해소하고, demo 전용 ADR 번호 D001/D002를 ADR-028/029로 바꿨다.
- 데모 설정 추가: `configs/demo-versions-ko.json`(Mac, 한국어 번역 + 버전 비교), `configs/demo-versions-gpu.json`(GPU 서버, 생성 + 버전 비교). 둘 다 서버/로컬에서 실제 실행 확인.

### 생성 품질 피드백 — 비교 설정/API/격자 준비 (2026-11-17)

- reference-ad-generation 스킬 적용. 프론트 기존/개선 후보 전환, 가장자리/생성 프롬프트 보강을 API에 연결하고 실제 문구/설정 metadata 기록. 기본 API 동작 보존.
- 회귀 테스트 실패(source_prompt 누락) 재현 후 수정. 전체 pytest 143 passed/1 skipped, setup PASS, JS syntax와 양쪽 diff 검사 PASS.
- 3×3 sequential sweep CLI: 계획만 생성하는 기본 모드, 명시적 실행, 같은 참조/seed, 셀별 응답 및 라벨 격자. 로컬 mock HTTP 9장 실행 PASS; GPU 화질 NOT_RUN, 화면 브라우저 확인은 host unavailable로 NOT_TESTED.
- 사용법/후속 범위: docs/GENERATION_FEEDBACK.md. 커밋/push/평가 브랜치 병합 없음.

### GPU 피드백 실제 검증 (2026-11-17)

- 사용자 요청으로 기존 RTX PRO 5000 서버 접속, 다른 프로젝트 vLLM 점유 확인. 별도 실행 폴더/현재 여유 기반 메모리 제한, 기존 프로세스/원격 작업트리 보존.
- 기존 로컬 가중치로 text-only 초기2장 + 대체제품5개×단계4개20장 =22장 REAL. 제품 불투명 픽셀 차이 전부0. reference/adapter3×3는 현재 여유 VRAM 부족으로 BLOCKED. 원본5제품 재현 아님.
- 서버 fixture/Git/심볼릭 링크 환경 보완 후143 passed + 마지막1 test 재검사passed, setupPASS. GPU 테스트 프로세스 종료 확인.
- 공유 결과/격자/측정/실행소스: docs/generation-feedback/GPU_VERIFICATION.md. 전체로그는 로컬 results/gpu-feedback-20261117/SUMMARY.md. 품질 개선은 일부 사례뿐이며 가방 접지 실패 지속. 기본값 최적화 주장 없음.

### 피드백 변경 GitHub 공유 준비 (2026-11-17)

- 기존 docs/evaluation-summary PR에 API/프롬프트/격자 CLI 및 GPU 검증 요약·측정·비교 격자 포함. 원본 데이터/가중치/비밀·전체 실행 로그는 추적하지 않음. Front의 feature/demo-video-tool PR에는 설정 비교 UI와 문서 반영.
