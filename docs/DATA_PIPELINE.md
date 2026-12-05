# Phase 1 데이터 파이프라인

CPU/mock 구현과 실물 처리는 별도 상태로 기록한다. 현재 BG60K 원본 ZIP/metadata와 Qwen 가중치가 없어 실제 처리는 BLOCKED다. 다음 단계 학습·생성은 실행하지 않는다.

## 출처·이용 조건 확인 (2026-11-10)

[BG60K 공식 저장소](https://github.com/Whileherham/BG60k)는 JD 배포 링크와 학술 목적 사용 제한(상업 사용 불가)을 안내한다. 실제 접근/다운로드는 하지 않았다. README는 bg60k_info 각 줄에 이미지명과 category가 있다고 설명하지만 원본 구분자·인코딩·실제 샘플은 확인하지 않았다. 따라서 구현은 명시적 normalized CSV(image_id,category)/JSON object를 지원하고 원본 txt 파싱은 샘플 검토 전 차단한다. 데이터 재배포 기능은 없다.

[Qwen 모델 카드](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)는 Apache-2.0을 표시한다. [Transformers Qwen3-VL 문서](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)의 Qwen3VLForConditionalGeneration/AutoProcessor API를 참고했다. 설치 환경에 torch/transformers가 없어 최소 버전 및 실제 API/VRAM 호환성은 미검증이다. 임의 ML 버전을 고정하지 않고 installed API 확인과 로컬 checkpoint/revision 검증을 실행 전 gate로 둔다. 원격 자동 다운로드 없이 local_files_only, frozen eval/inference로 준비한다.

## 실행

CPU 개발 설치는 [ENVIRONMENTS](ENVIRONMENTS.md). config YAML은 설계 기본값이며 현재 CLI는 명시적 인자를 사용한다. 설정을 조용히 읽는다고 가정하지 않는다.

```bash
.venv/bin/python scripts/smoke_data.py
.venv/bin/python -m pytest -q
```

smoke가 만드는 40장 이미지는 합성 테스트 fixture이며 실제 BG60K 광고가 아니다. manifest/caption/split 모두 is_mock=true. 모델 다운로드·GPU 호출 없이 실제 CLI를 순서대로 실행하고 결과/시간을 results/mock_data에 기록한다.

최근 smoke 결과를 사용해 각 단계를 재현하는 명령입니다. 원본 합성 ZIP은 보존하고 파생 산출물을 재검증합니다. mask/caption QC CSV에 기록한 사람 판단은 재실행으로 지우지 않습니다.

```bash
DATA_RUN=$(.venv/bin/python -c 'import json; print(json.load(open("results/mock_data/latest.json"))["run_path"])')
.venv/bin/python scripts/inspect_bg60k.py --images "$DATA_RUN/fixtures/synthetic_images.zip" --output "$DATA_RUN/archive_audit.json"
.venv/bin/python scripts/build_manifest.py --images "$DATA_RUN/fixtures/synthetic_images.zip" --masks "$DATA_RUN/fixtures/synthetic_masks.zip" --metadata "$DATA_RUN/fixtures/synthetic_metadata.csv" --metadata-format csv --output "$DATA_RUN/manifest.jsonl" --extract-dir "$DATA_RUN/extracted" --mock
.venv/bin/python scripts/audit_masks.py --manifest "$DATA_RUN/manifest.jsonl" --output-dir "$DATA_RUN/mask_qc" --limit 40
.venv/bin/python scripts/generate_captions.py --manifest "$DATA_RUN/manifest.jsonl" --output "$DATA_RUN/captions.mock.jsonl" --mock-captioner --limit 50 --qc-output "$DATA_RUN/caption_qc.csv"
.venv/bin/python scripts/validate_captions.py --input "$DATA_RUN/captions.mock.jsonl" --output "$DATA_RUN/caption_validation.json"
.venv/bin/python scripts/make_splits.py --manifest "$DATA_RUN/manifest.jsonl" --captions "$DATA_RUN/captions.mock.jsonl" --output-dir "$DATA_RUN/splits" --seed 42 --allow-mock
```

`--allow-mock`는 합성 검증용입니다. 생략하면 mock은 split에서 제외되어 eligible=0일 때 exit 1/BLOCKED가 됩니다. 실제 학습에는 이 옵션을 사용하지 않습니다. metadata/category가 없더라도 full-image manifest는 만들 수 있으나 실제 원본 txt 포맷은 검토 후 변환해야 합니다.

## 재시작·실패·QC

캡션은 image_id로 성공 결과를 건너뛰며 각 행을 fsync append합니다. 실패만 제한 재시도하고 오류 sidecar를 보존합니다. manifest hash/model revision/prompt가 바뀌면 새 output 경로를 사용합니다. 끊긴 마지막 줄은 `--repair-tail`에서 원본 백업 후 복구하며 중간 손상/중복은 오류입니다. `.lock`이 남았다면 실행 중인 writer 여부를 확인한 뒤 복구합니다. `--batch-size`는 직렬 micro-batch 단위이며 GPU 벡터화 batch가 아닙니다. 100장 초과는 별도 대량 실행 승인과 `--allow-bulk`가 필요합니다.

마스크는 original/white_product/black_product 세 패널을 만들어 40장 검수 대상으로 저장합니다. 실제 극성은 unknown이며 사람이 확인해야 합니다. full-image 기본을 유지합니다. caption QC는 소규모 40개, 실제 규모에서는 200~300개 검수를 준비합니다. 템플릿 생성은 사람 검수 완료가 아닙니다.

## 생성 파일 예시

- `manifest.jsonl`: 실제 추출 경로, SHA/pHash, category, group, mock 상태. 예시 3개는 [계약 예시 JSON](../tests/fixtures/contract_examples.json)의 manifest 배열.
- `captions.mock.jsonl`: 영어 mock 설명, model/revision/prompt/time/status. 같은 JSON의 captions 배열에 예시 3개.
- `splits/{train,val,test}.jsonl`, `splits/split_report.json`: seed/입력 해시/누수·category 분포.
- `mask_qc/annotation_template.csv`, `caption_qc.csv`: 사람 판단 입력용. 판정은 아직 비어 있습니다.

## 실제 실행 근거


최종 검증일 2026-11-11. 검증된 smoke: `results/mock_data/20261111T030027Z-a3e3e1ba/smoke_report.json` (CPU_MOCK).
40 manifest → 40 valid mock captions → 40 groups → train/val/test **32/4/4**, 누수 없음. 재시작은 skipped_existing=40, written=0.
실측 전체 시간 **0.766초**, 최대 자식 프로세스 peak RSS **38,764,544 bytes**. 이는 OS RUSAGE_CHILDREN ru_maxrss이며 전체 동시 메모리나 GPU VRAM 측정이 아니다. 실물 데이터 처리 속도 추정에 사용하지 않는다.

CPU/mock 전체 테스트 56개 통과 근거는 최종 pytest 로그와 함께 SETUP_VERIFICATION(문서 삭제됨 · git 기록 참조)에 기록한다. 실제 BG60K/Qwen 처리, 실물 mask polarity, 실제 캡션 품질과 처리시간/VRAM은 **BLOCKED / 미검증**이다.
