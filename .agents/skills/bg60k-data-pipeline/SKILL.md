---
name: bg60k-data-pipeline
description: "BG60K ZIP 감사, manifest, 마스크, frozen Qwen 스타일 캡션, 샘플 QC와 그룹 split을 만들거나 검토할 때 적용한다. CLIP 학습, 검색 성능 평가, 광고 이미지 생성만 수행하는 작업에는 적용하지 않는다."
---

# BG60K 데이터 파이프라인

## 입력과 출력

- 입력: 사용자가 준비한 이미지 ZIP, 선택적 마스크 ZIP, `bg60k_info.txt`, 데이터·캡션 설정, 기존 처리 기록.
- 출력: ZIP 감사 보고서, manifest JSONL, captions JSONL, 마스크/QC 보고서, 그룹 단위 train/val/test JSONL과 provenance.
- 필드·타입은 [DATA_CONTRACT](../../../docs/DATA_CONTRACT.md)를 기준으로 한다. 구현 순서와 담당자는 [PLANS](../../../PLANS.md), 환경은 [ENVIRONMENTS](../../../docs/ENVIRONMENTS.md)를 읽는다.

## 절차

1. 기존 ZIP과 메타데이터 존재 여부부터 조사한다. 대상은 `imgs_4` + `imgs_9`, 사용자 지정 후보 12,658장이다. 실제 수령/감사 개수와 구분하며 기존 다운로드를 교체하지 않는다. ZIP 중앙 디렉터리에서 실제 개수·ID·경로·중복·압축 손상을 감사한다.
2. 메타데이터 샘플을 보고 파서를 구현한다. v2는 확장자 없는 문자열 ID (`"4"`)를 사용하고 동일 ID의 서로 다른 파일은 충돌로 기록한다. 계약의 경로 규칙에 따라 안전하게 추출하며 절대경로, `..`, symlink를 통한 경로 탈출을 거절한다. 원본 ZIP은 변경하지 않는다.
3. 이미지 디코딩, 크기, SHA-256, pHash, 누락 메타데이터를 확인해 manifest를 만든다. pHash 유사성은 그룹 후보이며 자동 삭제 근거가 아니다. 제외 사유와 상태를 보존한다.
4. 마스크를 30~50개 오버레이로 검토하여 극성을 확인한다. 확인 전 `unknown`을 유지한다. 이진 마스크의 리사이즈는 nearest neighbor를 쓰며 합성 alpha와 분리한다. 마스크 없음은 명시적 상태이며 전체 이미지 대조군을 유지한다.
5. 설치된 Transformers API와 `Qwen/Qwen3-VL-4B-Instruct` 접근·revision·라이선스를 확인한 뒤 frozen 캡셔너를 연결한다. 영어 배경 스타일의 palette, lighting, background, composition, style_caption_en 다섯 문자열만 생성하며 안 보이는 특성은 `unknown`으로 둔다. 제품 정체성 중심 문장과 근거 없는 세부 묘사를 QC한다.
6. 스키마 검증, 빈 문장·malformed JSON·실패 상태 기록, `image_id`별 resume/skip-existing/incremental append를 구현한다. 재시작 중 중복 레코드나 부분 쓰기를 검사한다. mock 캡션은 필드와 경로에서 식별하며 실제 학습 입력에서 기본 제외한다.
7. 승인된 실모델 실행은 먼저 50~100장 파일럿으로 제한하고 이후 200~300장 사람 QC를 계획한다. Qwen 출력은 noisy pseudo-label이며 정답이 아니다. CLIPScore를 정답 또는 자동 삭제 기준으로 쓰지 않는다.
8. SHA/pHash/광고 시리즈의 중복 그룹을 고정한 뒤 seed와 정렬 규칙을 기록해 split한다. 그룹 교차와 ID 중복을 검사한다. 실제 학습 입력에는 schema-valid, real caption, 존재하는 이미지가 모두 필요하다. mock 파이프라인 검증은 별도 경로에 둔다.

## 재사용 명령

모든 명령은 저장소 루트 기준이다. 현재 CPU 파이프라인과 설정 검증:

```bash
.venv/bin/python scripts/validate_setup.py
.venv/bin/python -m pytest -q
git diff --check
```

다음 CLI는 Prompt 1에서 구현했다. `--help`로 실제 인자를 확인하고 작은 fixture부터 사용한다. 실물 BG60K 원본 포맷과 Qwen 실행은 아직 미검증이다:

```bash
.venv/bin/python scripts/inspect_bg60k.py --help
.venv/bin/python scripts/build_manifest.py --help
.venv/bin/python scripts/audit_masks.py --help
.venv/bin/python scripts/generate_captions.py --help
.venv/bin/python scripts/make_splits.py --help
.venv/bin/python scripts/smoke_data.py
```

## 성공 체크와 실패 처리

- CPU 합성 fixture에서 손상 ZIP/비이미지 PNG/누락 메타데이터/경로 탈출/ID 충돌/마스크 반전·크기 불일치/재시작/빈 캡션/그룹 누수 테스트를 먼저 실패시킨 뒤 통과시킨다.
- 30~50장 합성 fixture의 audit → manifest → mock caption → validate → split 결과 개수와 로그를 남긴다. 이는 실제 BG60K/Qwen 검증 성공을 뜻하지 않는다.
- 실물 자료가 없으면 CPU 구현을 진행하고 실물 실행은 `BLOCKED`로 기록한다. 손상 파일은 제외 사유와 함께 격리하고, 극성 미확인은 마스크 의존 경로만 보류한다. Qwen 호환성 실패 시 오류·버전을 기록하며 다른 대형 모델로 임의 대체하지 않는다.
- 샘플 결과, 변경된 계약, 실제 명령/결과를 [PLANS](../../../PLANS.md)에 반영한다. 상세 다음 작업은 [Prompt 1](../../../prompts/01_BG60K_Data_Pipeline.txt)을 따른다.

## 자원 절약

ZIP 목록 감사와 CPU fixture를 먼저 수행한다. 캡션은 성공한 ID를 재사용하며 배치 실패만 제한적으로 재시도한다. 모델·대량 데이터 다운로드, GPU 실행과 12K 대량 캡셔닝은 별도 승인 범위다. 데이터나 가중치를 Git에 추가하지 않는다.

실데이터 수령 시 [QWEN_DELIVERY_READINESS](../../../docs/QWEN_DELIVERY_READINESS.md)의 import/preflight를 먼저 실행한다. v1 7필드/bg60k ID는 계속 읽을 수 있지만 파일 내 버전 혼합은 거절한다. 변환은 `--migrate-legacy`로 새 파일에만 수행하고 split/index를 재생성한다. 토크나이저 가중치가 아닌 로컬 CLIP tokenizer 파일이 없으면 77-token 검사는 BLOCKED다.
