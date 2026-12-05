# Qwen 전체 데이터 검증 및 파일럿 준비 — 2026-11-12

**전체 데이터 preflight PASS.** imgs_9 수령 후 12,658장 전체를 검증했다. 실제 학습은 사람 QC·GPU 환경/승인 대기이며 NOT_RUN이다. main에서 작업했고 feature 브랜치는 보존했다. 원본10개는 `data/incoming/qwen-20261112/`, byte hash는 `receipt.json`이다. 원본 수령 파일·비교 캡션을 덮어쓰거나 합치지 않았다.

| 항목 | 실제 확인 결과 |
|---|---|
| 메인 5필드 | 12,658 unique/schema-valid/real 표시; 학습 텍스트는 이 파일의 style_caption_en |
| 단일 문장 비교 | 12,658 unique/valid, 메인과 ID 동일; 별도 보존 |
| 기존 pilot50 | 50 valid; 전체 집합의 부분집합; 신규 학습 pilot과 별개 |
| 실제 CLIP 토큰 길이 | 메인 최대37, 단일문장45, pilot50 32. 특수 토큰 포함, 77 초과 모두0 |
| Qwen provenance | Qwen/Qwen3-VL-4B-Instruct, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, 메인 prompt background-style-v2. 제공 metadata 일관성 확인이며 upstream 실행 자체를 독립 인증한 것은 아님 |
| 오류3건 | ID1079/3584/32509 모두 오류 timestamp 이후 최종 valid 존재 |
| trainable export | 전체 ID/style/model/prompt 및 bg60k_info category 일치. 전달 image_path/group은 재사용하지 않음 |
| bg60k_info | 빈 줄 제외63,293개 파싱; 파일명 끝4/9의 ID 집합12,658과 수령 ID 정확히 일치. normalized categories.json 저장 |
| 이미지 | imgs_4 6,329 + imgs_9 6,329 = 12,658. 전체 decode/EXIF 크기/SHA/pHash 및 실제 경로 검증, 제외·metadata 누락0 |
| train / val / test | **10,126 / 1,266 / 1,266**, seed42. 12,324 전역groups; 묶음 간 중복group131개도 같은 split. group/SHA 누수0 |
| 학습 파일럿 | **2,000장 / 1,949개 whole train group**. held-out 교차0, seed42 재선택 동일, val/test 파일 hash 불변. pilot-selection.json에 전체 ID/hash 기록 |
| 사람 QC | **100장: imgs_4 50 + imgs_9 50**. 실제 이미지·5필드·단일문장 HTML, ratings.csv. 기존 qc50/판정 보존. 사람 판정 NOT_DONE; 전체 성능을 추정하는 무작위 표본은 아님 |
| CLIP 실모델 CPU smoke | **PASS**: 512D norm, text/projection 동결, vision q/v LoRA147,456개, adapter 저장/재로드, 실제 tokenizer77/78 경계. 학습 NOT_RUN |

QC: [index.html](../results/received-qwen-20261112/qc100/index.html), [ratings.csv](../results/received-qwen-20261112/qc100/ratings.csv). 중복group 사람 검토: [duplicate-group-review.csv](../results/received-qwen-20261112/duplicate-group-review.csv). 최신 전체 검증: `results/received-qwen-20261112/full-ready.json`(PASS), `global-group-audit.json`. 이전 수령 단계 결과: `results/received-qwen-20261112/receipt-validation.json`, `checkpoint-smoke.json`, `bridge-tests.txt`(관련21 passed).

CLIP은 기존 로컬 HF cache의 revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`을 사용했다. weights SHA `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`, source manifest/checksum을 로컬에 기록했다. 다운로드나 원격 출처 재인증은 하지 않았다. CPU smoke 6.45초/peak process RSS1,376,600,064bytes; GPU VRAM/AMP/실학습 성능은 미측정. 명령/로그는 같은 results 폴더의 `checkpoint_smoke.py`, `checkpoint-smoke.log`다.

## 실행한 전체 Manifest/import/split 명령

`data/raw/bg60k_imgs_9` 수령 후 아래 Manifest/import/split/final preflight를 실행했다. 아래는 재현용 명령 기록이며 **이미 생성한 output에 다시 실행하지 않는다**. 재검사가 필요하면 새 report/output 경로를 지정한다. 기존 전달 group을 사용하지 않고 두 로컬 묶음 전체를 함께 그룹화했다.

```bash
.venv/bin/python scripts/build_manifest.py --schema-version 2.0.0 \
  --images data/raw/bg60k_imgs_4 --images data/raw/bg60k_imgs_9 \
  --metadata data/processed/qwen-received-20261112/categories.json --metadata-format json \
  --extract-dir data/processed/bg60k-4-9-local \
  --output data/manifests/bg60k-4-9-local-v2.jsonl
.venv/bin/python scripts/import_qwen_data.py --source-format qwen-v2 \
  --manifest data/manifests/bg60k-4-9-local-v2.jsonl \
  --captions data/incoming/qwen-20261112/bg60k_4_9_full_v2.jsonl \
  --output-dir data/processed/qwen-4-9-ready
.venv/bin/python scripts/validate_real_data.py \
  --manifest data/processed/qwen-4-9-ready/manifest.jsonl \
  --captions data/processed/qwen-4-9-ready/captions.jsonl --expected-count 12658 \
  --tokenizer-dir checkpoints/clip-tokenizer \
  --tokenizer-revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
  --report results/received-qwen-20261112/full-before-split.json
```

split 전 검사 명령은 선택적이다. 이번에는 Manifest 생성에서 전체 valid/제외0 및 import의 계약 통과를 확인한 뒤 split을 생성하고, 아래 최종 preflight를 한 번 실행했다. split 없이 실행하면 BLOCKED/exit2가 정상이다. errors가 있으면 먼저 해결한다. 파일 손상/ID 충돌로 제외가 생기면 원본과 사유를 검토하고 caption/valid Manifest ID를 명시적으로 맞춘다. 이 상황에서 자동 삭제하거나 count를 임의로 낮추지 않는다.

```bash
.venv/bin/python scripts/make_splits.py \
  --manifest data/processed/qwen-4-9-ready/manifest.jsonl \
  --captions data/processed/qwen-4-9-ready/captions.jsonl \
  --output-dir data/processed/qwen-4-9-ready/splits --seed 42
.venv/bin/python scripts/validate_real_data.py \
  --manifest data/processed/qwen-4-9-ready/manifest.jsonl \
  --captions data/processed/qwen-4-9-ready/captions.jsonl \
  --splits data/processed/qwen-4-9-ready/splits --expected-count 12658 \
  --tokenizer-dir checkpoints/clip-tokenizer \
  --tokenizer-revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
  --report results/received-qwen-20261112/full-ready.json
```

그룹 크기 때문에 80/10/10 목표가 정확한 행 비율과 다를 수 있다. 실제 split 크기와 최종 preflight PASS는 위 표에 기록했다. 학습용 선택은 아래 API로 train 내부 whole group만 사용한다. 동일 seed/limit으로 GPU CLI가 같은 선택을 재현한다.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from adstyle.clip.dataset import StyleDataset
from adstyle.utils.artifacts import write_json
p=Path('data/processed/qwen-4-9-ready')
d=StyleDataset(p/'manifest.jsonl',p/'captions.jsonl',p/'splits','train')
d.limit_train(2000,42)
assert 1500 <= len(d) <= 2000
out=Path('results/received-qwen-20261112/pilot-selection.json')
assert not out.exists()
write_json(out,{'seed':42,'rows':len(d),'image_ids':[r['image_id'] for r in d.rows],
                'data_hashes':d.provenance,'training':'NOT_RUN'})
PY
```

## GPU 환경과 승인 후 학습 명령 — 미실행

Linux NVIDIA24GB, 충분한 디스크, 같은 프로젝트 상대경로의 실제 데이터/고정split/checkpoint 필요. Mac 환경 constraints를 CUDA 검증 완료로 취급하지 않는다. 아래 설치/환경 검사는 승인된 GPU 환경에서만 실행하며, 현재 CUDA wheel 호환성은 NOT_TESTED다. 패키지 설치와 외부 파일 전송도 현재 수행하지 않았다.

```bash
python3.11 -m venv .venv-cuda
.venv-cuda/bin/python -m pip install -e '.[clip,dev]'
.venv-cuda/bin/python -c 'import torch,transformers,peft; print(torch.__version__,transformers.__version__,peft.__version__,torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
.venv-cuda/bin/python -m pip freeze > results/clip-cuda-environment.txt
```

프로젝트 clip extra의 Torch2.15.0/Transformers4.57.6/PEFT0.21.2가 대상 환경에서 설치/실행되는지 확인한다. 실패하면 설치 오류를 남기고 중단하며 다른 버전을 조용히 대체하지 않는다. tokenizer/가중치는 제공된 source manifest와 일치해야 한다.

**실행 조건:** 전체 preflight PASS + 캡션/전역 중복 그룹 사람 QC + GPU 승인. `--gpu-approved` 자체가 허가를 뜻하지 않는다.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-cuda/bin/python scripts/train_clip_lora.py \
  --manifest data/processed/qwen-4-9-ready/manifest.jsonl \
  --captions data/processed/qwen-4-9-ready/captions.jsonl \
  --splits data/processed/qwen-4-9-ready/splits --train-limit 2000 \
  --model-dir checkpoints/clip-vit-base-patch32 \
  --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
  --device cuda --gpu-approved --precision fp16 --batch-size 16 --gradient-accumulation 2 \
  --learning-rate 0.0001 --weight-decay 0.01 --epochs 3 --max-steps 150 \
  --patience 2 --seed 42 --rank 4 --alpha 8 --loss-mode baseline \
  --output results/clip/qwen-main-pilot-001
```

실행 전 동일 명령에 `--dry-run`으로 데이터/config를 확인한다(이 dry-run도 CUDA 가용성을 요구). AdamW, frozen text/base/projection, vision q/v LoRA, fp16 GradScaler. accumulation은 optimizer 묶음이며 in-batch negatives를32개로 늘리지 않는다. OOM이면 batch/precision을 명시적으로 재설정하고 기록한다. checkpoint 경로는 run.json의 latest_checkpoint를 사용하고 resume 시 같은 데이터/seed/limit을 유지한다. 단일문장 대조군/전체12,658장 학습은 자동 실행하지 않는다.

전역 그룹 통계: 다중 이미지group258개, 최대15장, 동일 SHA 중복group120개. pHash threshold4로 만든 후보group의 의미적 타당성과 미검출 유사 이미지는 사람 검토 대상이다. 프로그램 누수0을 모든 의미적 중복 검토 완료로 해석하지 않는다.

최종 실행 요약: `results/received-qwen-20261112/full-data-summary.json`. 파일럿 묶음별 구성 {'bg60k_imgs_4': 1014, 'bg60k_imgs_9': 986}; 선택 과정은 실제 Dataset 진입점의 전체 검증을 통과했으며 모델/Trainer를 로딩하지 않았다. 이번 재개는 소스 변경 없이 실제 데이터 CLI/API를 실행한 단계이므로 이미 통과한 pytest/CLIP 모델 smoke를 반복하지 않았다.
