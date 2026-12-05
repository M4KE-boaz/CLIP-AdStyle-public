# CLIP-Based Ad Style Retrieval

> 데모 문서 — GPU 없이 실행: [docs/CPU_DEMO.md](docs/CPU_DEMO.md). 켜기/끄기: [docs/DEMO_OPERATIONS.md](docs/DEMO_OPERATIONS.md). 웹 구현용 앱 파이프라인: [docs/APP_PIPELINE.md](docs/APP_PIPELINE.md). 웹 프론트(M4KE-boaz/Front) 연동 · REST API: [docs/WEB_FRONT.md](docs/WEB_FRONT.md). 평가 결과 정리: [docs/EVALUATION_SUMMARY.md](docs/EVALUATION_SUMMARY.md).

CLIP 기반 광고 스타일 검색 및 참조 이미지 기반 제품 광고 생성 프로젝트입니다. 제품 사진 1장과 영어 스타일 문장으로 BG60K 광고 Top-5를 찾고, 선택한 실제 광고를 참조해 새 배경을 생성하는 것이 목표입니다. BOAZ 4인 팀, 4주, 총 예산 150,000원 이하로 진행합니다.

## 현재 상태

- **Setup 완료:** 규칙·실행 계획·정확한 데이터 계약·네 Codex Skills·설정과 검증 도구.
- **Phase 1 CPU_MOCK 구현:** ZIP 감사/안전 추출 → manifest/중복 그룹 → 마스크 오버레이 → mock 캡션/재시작 → 검증 → 그룹 split. 40장 합성 E2E를 실행했습니다.
- **실제 BG60K/Qwen 처리 미검증:** Phase 1 완료 후 `data/raw/bg60k_imgs_4`와 원본 metadata가 추가되었습니다. 전체 감사/캡셔닝은 하지 않았고 Qwen 가중치·환경은 없습니다. Qwen API 래퍼는 준비했으나 실모델 실행 검증은 하지 않았습니다.
- **Phase 2 CPU 생성 파이프라인:** 제품 alpha/배치/mask/원본 재합성, mock A/B 비교, local-only SD1.5/IP-Adapter 래퍼를 구현했습니다. 실제 SD/IP 생성은 NOT_TESTED입니다.
- **Phase 3 CPU_MOCK 구현:** vision-only PEFT LoRA 한 step, checkpoint/resume, 전체 재색인, NumPy 검색, 사람 평가 pool/지표 CLI를 구현했습니다. 실제 CLIP 학습·성능 평가는 NOT_RUN/BLOCKED입니다. 실제 학습 성공·생성 품질·스타일 검색 개선을 주장하지 않습니다.

## 로컬 Gradio 시연

```bash
.venv/bin/python -m pip install -e '.[dev,clip,ui,rembg-cpu]' -c constraints/demo-cpu-tested.txt
.venv/bin/python app.py --mock
```

`http://127.0.0.1:7860`에서 제품 업로드 → 영어 스타일 → **Search Top-5** → 참조 선택 → 별도 **Generate** → PNG/JSON 저장을 실행합니다. 예제 제품은 최초 실행 후 `results/demo/assets/product.png`입니다. RGB 사용자 사진은 기존 local rembg 또는 직접 만든 mask가 필요합니다.

**CPU MOCK** 배지/저장 배너가 표시되는 개발 시연입니다. 실제 학습된 CLIP/BG60K index와 SD/IP weights가 준비되면 operator config로 연결하며, 현재 실생성은 BLOCKED입니다. reference-conditioned 실기능은 호환 모델에서 성공한 REAL/GO smoke가 있어야 활성화됩니다. 참조 제품이 복사되는 content leakage 위험, 제품 외형 보존과 접촉 그림자·조명 자연스러움의 차이를 UI에 표시합니다.

```bash
.venv/bin/python scripts/demo_smoke.py
# 기존 Phase 3 mock adapter를 재학습 없이 연결하는 브라우저 검사:
.venv/bin/python scripts/demo_smoke.py --browser --clip-run results/clip/phase3-verified \
  --product data/demo/product_test.png
```

브라우저 검사에는 `.[ui-test]`와 이미 설치된 Chrome/Chromium이 필요합니다. 모델 준비 목록, 실제 GPU 연결 설정, 담당별 API 경계, 실행 스냅샷은 [로컬 통합 안내](docs/LOCAL_DEMO.md)를 참조하세요.

## 로컬 시작 (저장소 루트)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,clip,ui]' -c constraints/demo-cpu-tested.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/validate_setup.py
.venv/bin/python scripts/smoke_data.py
git diff --check
```

smoke는 작은 합성 이미지 40장과 마스크 ZIP을 생성하며 GPU/모델/데이터 다운로드를 하지 않습니다. 결과 디렉터리는 매 실행 새로 만들고 `results/mock_data/latest.json`에 위치와 실제 명령·개수·시간·RSS를 기록합니다. 전체 데이터와 모델 산출물은 Git 제외합니다. 작은 텍스트 계약 예시는 `tests/fixtures/`에서 추적합니다.

개별 CLI 다섯 개 이상, 결과 파일 예시와 재시작/복구 옵션은 [데이터 실행 안내](docs/DATA_PIPELINE.md)에 있습니다. YAML 설정은 설계 기본값이며 현재 데이터 CLI는 명시적 인자로 실행합니다.

## 설계와 다음 단계

CLIP `openai/clip-vit-base-patch32`의 vision attention q_proj/v_proj에만 LoRA를 학습하고 text/base weights는 동결합니다. 학습 후 gallery를 재임베딩하여 NumPy 정규화 내적으로 Top-5를 검색합니다. 평가 gallery와 데모 gallery를 분리하고 사람 질의·라벨로 비교합니다.

Qwen·SD1.5·IP-Adapter는 frozen입니다. 생성에는 검색된 실제 광고 이미지 파일을 IP-Adapter에 전달하며 검색 벡터를 전달하지 않습니다. rembg로 얻은 제품을 배치하고 배경만 inpaint한 뒤 원본 제품 foreground를 재합성할 계획입니다. 배치된 제품 픽셀 보존과 현실적인 그림자·조명 일치는 별개이며 생성은 독립 기술 위험입니다.

현재 BG60K 대상은 imgs_4 + imgs_9, 사용자 지정 전체 후보 12,658장입니다. 로컬 수령·감사 완료 개수와 구분합니다. 기존 다운로드를 우선하고 ZIP 내용·ID 범위·마스크 극성은 감사 전 가정하지 않습니다. 원본 ZIP과 metadata가 준비되면 `data/raw/`에 두거나 CLI에 로컬 입력 경로를 지정합니다. 원본 metadata 샘플 검토·사용 허가 확인이 필요합니다. 실물 없이 CPU 구현은 검증할 수 있습니다.

- [목표](GOALS.md), [실행 계획·담당](PLANS.md), [재호출 프롬프트](PROMPTS.md)
- [구조/API](docs/ARCHITECTURE.md), [데이터 계약](docs/DATA_CONTRACT.md), [결정 로그](docs/DECISIONS.md)
- [환경·설치](docs/ENVIRONMENTS.md), [비용·위험](docs/COST_AND_RISKS.md)
- [데이터 검증·실행법](docs/DATA_PIPELINE.md)

네 스킬은 `.agents/skills/`에 있습니다. 데이터 작업은 `$bg60k-data-pipeline`, 학습·검색은 `$clip-lora-retrieval`, 생성은 `$reference-ad-generation`, 독립 평가는 `$retrieval-evaluation`로 호출합니다. 현재 Phase 4 로컬 Gradio 통합까지 구현했습니다. 실모델/GPU 실행은 별도 승인·자료 준비가 필요합니다. GPU·대형 다운로드·유료 실행은 현재 승인 범위가 아닙니다.


## 제품 사진으로 CPU 생성 경로 검사

```bash
.venv/bin/python scripts/generation_smoke.py --dry-run \
  --product data/demo/product_test.png \
  --rembg-model checkpoints/rembg/u2netp.onnx \
  --reference data/raw/bg60k_imgs_4/30224.png
```

이 명령은 실제 CPU rembg와 **mock diffusion**을 사용합니다. SD/IP 가중치를 받거나 GPU를 사용하지 않습니다. 사용자 제품 사진은 Git 제외이며 BG60K는 참조 입력으로만 전달합니다. 환경/결과/실모델 승인 후 명령은 [생성 호환성 기록](docs/GENERATION_COMPATIBILITY.md)에 있습니다.

## CPU CLIP·검색 검증

```bash
.venv/bin/python scripts/smoke_clip.py
.venv/bin/python scripts/make_eval_pool.py --templates --count 50 --output results/human-query-template
```

첫 명령은 합성 20장과 작은 무작위 CLIP으로 실제 LoRA optimizer step, 저장·재로드, held-out index, 검색과 toy 지표를 검사합니다. pretrained CLIP 학습이나 성능 개선 증거는 아닙니다. 두 번째 명령의 50개 질의는 빈 template이며 사람이 직접 작성해야 합니다. 실제 label이 없으면 metrics=null/BLOCKED입니다. CLI별 실행법, 승인 후 NVIDIA pilot 예시, checkpoint/resume, loss 정책과 메모리 위험은 [검색 파이프라인 안내](docs/RETRIEVAL_PIPELINE.md)를 참조하세요.

## 실제 Qwen 데이터 수령 준비

v2는 확장자 없는 문자열 ID와 `palette / lighting / background / composition / style_caption_en` 5필드를 사용합니다. v1 자료는 보존하며 명시적 새 파일 변환만 허용합니다. 수령 JSONL import, CPU 사전검사, 승인 후 그룹 단위 pilot 명령은 [QWEN_DELIVERY_READINESS](docs/QWEN_DELIVERY_READINESS.md)에 있습니다. 실제 tokenizer가 없으면 77-token 검사는 BLOCKED로 남습니다.
