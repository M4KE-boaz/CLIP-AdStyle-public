# CLIP LoRA·검색·사람 평가 실행 안내

## 검증 범위

Phase 3 구현은 **CPU_MOCK**다. 20장 합성 fixture(12 train / 2 val / 6 test), 작은 무작위 초기화 CLIP, 실제 PyTorch autograd/AdamW와 PEFT를 사용한다. 실제 `openai/clip-vit-base-patch32` 가중치를 받거나 학습하지 않았다. 실제 pretrained checkpoint의 512D 출력, CUDA AMP·VRAM·속도, 스타일 검색 개선은 **NOT_TESTED**다. 사람 질의·relevance labels가 없으므로 실제 P@5/nDCG@5는 **BLOCKED**다. 수치가 있는 `toy_metrics.json`은 산술/연결 테스트일 뿐이다.

현재 Mac 검증 버전은 Python 3.13.2, Torch 2.15.0, Transformers 4.57.6, PEFT 0.21.2다. [CPU constraints](../constraints/clip-cpu-tested.txt)는 이 환경의 패키지 기록이며 NVIDIA 설치 호환성을 보장하지 않는다. Diffusers 등 생성 패키지와 동시에 올려 GPU 테스트하지 않는다.

```bash
.venv/bin/python -m pip install -e '.[dev,clip]' -c constraints/clip-cpu-tested.txt
.venv/bin/python -m pytest tests/test_clip.py tests/test_retrieval_pipeline.py -q
.venv/bin/python scripts/smoke_clip.py
```

smoke는 새 `results/clip/<run>/`에 fixture, checkpoint, 두 index, 두 ranking, toy labels/metrics, `report.json`을 만든다. GPU·pretrained 가중치·실데이터 없이 실행한다. `is_mock=true`가 모든 파생 데이터에 전파되며 기본 실학습에서 거절된다.

## 모델·학습 계약

`StyleDataset`은 전체 train/val/test를 먼저 감사한다. manifest/caption/split schema, ID join, mock 상태, 파일 SHA/크기/손상, split source SHA, ID/group/SHA 누수를 검사한다. 잘못된 assigned row는 조용히 건너뛰지 않고 오류로 중단한다. 제외·잘못된 캡션은 Phase 1에서 수정해 split을 다시 만든다. 영어/배경 전용 설명의 의미적 정확성은 자동 스키마 검사로 보장하지 않는다. 실제 Qwen pseudo-caption은 사람 QC가 필요하다.

vision attention 객체를 `named_modules()`로 순회하고 각 `self_attn`의 실제 `nn.Linear` q_proj/v_proj 전체 이름을 발견한 뒤, 그 이름에만 맞는 정규식으로 PEFT를 적용한다. suffix만 사용해 text tower를 잡지 않는다. text/base/projection/logit_scale은 frozen이다. `print_trainable_parameters`, trainable 이름/개수, step별 gradient norm과 frozen gradient 부재를 기록한다. synthetic 1-layer 모델의 실제 target은 다음 두 개이며 r=4에서 trainable **512개**, 전체 **67,649개**다. 실제 12-layer checkpoint의 이름/수는 로컬 승인 실행 시 다시 탐색해야 한다.

```text
vision_model.encoder.layers.0.self_attn.q_proj
vision_model.encoder.layers.0.self_attn.v_proj
```

이미지/문장 projected features는 float32 512D로 검사하고 L2 정규화한다. mock tokenizer는 77자리 UTF-8 byte tokenizer이며 실제 CLIP BPE와 다르다. real은 같은 로컬 CLIPProcessor/tokenizer를 양쪽에서 사용한다. 캡션은 77 tokens에서 명시적으로 truncate하고 step/validation 로그에 건수를 남긴다. 질의는 조용히 자르지 않고 오류를 낸다. EXIF orientation 처리 후 RGB로 전처리한다.

기본 loss는 고정 temperature=0.07에서 두 방향 cross entropy의 평균이다. frozen `logit_scale`을 학습시키지 않는다. `mask_ambiguous`는 동일 duplicate group/공백·대소문자 정규화 후 동일 캡션 및 선택적 검토 style group을 negative에서 제거한다. 거의 같은 캡션/스타일의 의미적 유사성을 자동으로 정답 처리하지 않는다. `multi_positive`는 사람이 검토한 관계 파일이 있을 때만 허용하고, positive 합의 logsumexp / 허용된 모든 후보 합의 logsumexp를 양방향 평균한다. 모든 후보가 positive면 loss=0이며 유익한 학습 신호가 없을 수 있다. baseline은 반복/유사 스타일이 false negative일 위험을 그대로 갖고 ambiguous pair 수를 보고한다.

선택적 관계 JSONL(`--style-relations`)은 train ID만 포함한다:

```json
{"image_id":"bg60k/123","style_group":"reviewed-warm-minimal-1","human_reviewed":true,"evidence":"Reviewer A compared palette, lighting and surface; product category ignored."}
```

`TrainConfig`/CLI가 실행 설정의 기준이다. [clip_train.yaml](../configs/clip_train.yaml)은 안전 기본값의 문서이며 자동 GPU 실행을 켜지 않는다. AdamW는 LoRA만 받으며 기본 lr=1e-4, weight_decay=.01, max_grad_norm=1이다. 마지막 불완전 train microbatch는 버리고 건수를 기록한다. accumulation의 마지막 묶음은 실제 microbatch 수로 나눈다. **gradient accumulation은 contrastive negative pool 크기를 늘리지 않는다.** 작아진 microbatch의 false negatives/negative 다양성 문제는 별도 실험 대상이다. validation은 고정 baseline InfoNCE로 감시하며 retrieval 품질의 대체 지표가 아니다.

CPU mock은 fp32 전용, real training은 승인된 NVIDIA CUDA 전용이다. MPS는 NOT_TESTED로 거절한다. fp16은 `torch.amp.GradScaler('cuda')`, bf16은 장치 지원 검사 후 scaler 없이 autocast한다. loss reduction은 fp32이며 nonfinite gradient는 오류다. OOM은 설정/오류를 기록하고 종료하며 자동 장치 전환/재시도하지 않는다. microbatch 축소와 accumulation 증가를 검토하되 직접 승인 범위 안에서 재실행한다.

checkpoint마다 safetensors adapter, adapter/base/data/config hash, optimizer/scaler, torch CPU/CUDA RNG, epoch/next_batch/step, best validation 및 early-stop 상태를 저장한다. deterministic epoch shuffle로 중간 optimizer boundary 재개를 지원한다. `state.pt`는 `weights_only=True`로 읽는다. source/설정/해시/버전이 다르면 거절한다. resume에서 epochs/max_steps만 늘릴 수 있다. epoch 중간 중단의 validation은 진단용으로만 기록하고 early-stop state를 진행하지 않는다. `best_checkpoint.json`은 완료된 epoch에서 검증 loss가 가장 낮았던 경로이며 최종 checkpoint가 항상 best는 아니다. full training 자동 전환은 없다.

## 로컬 checkpoint와 승인 후 CUDA pilot

모든 real loader는 `local_files_only=True`다. checkpoint 폴더는 `openai/clip-vit-base-patch32`의 승인받아 확보한 특정 40자리 commit snapshot과 processor여야 한다. 원본 제공처/revision을 검토한 후 `adstyle_source.json`에 다음을 기록한다. `files`는 폴더의 `.json/.txt/.safetensors/.bin` 파일 모두(이 source 파일 제외)의 basename→SHA256 mapping이다. loader는 실제 bytes와 전체 mapping을 비교한다. 이 기록은 제공자가 확인한 원본 provenance이며 네트워크로 출처 진위를 자동 인증하지 않는다.

```json
{"model_id":"openai/clip-vit-base-patch32","revision":"<40-hex-approved-commit>","files":{"config.json":"<sha256>","model.safetensors":"<sha256>","...":"<all processor/tokenizer files>"}}
```

다음은 **실행하지 않은 승인 후 예시**다. `--gpu-approved`는 이미 받은 승인을 기록하는 인자이며 그 자체로 허가가 아니다. 먼저 유효한 train 1,500~3,000개 및 분리된 val/test split을 준비한다. 12K 전체 train split은 pilot gate가 거절한다. 모델/데이터 다운로드, 유료 GPU 확보는 이번 단계에서 하지 않았다.

```bash
.venv/bin/python scripts/train_clip_lora.py \
  --manifest data/processed/pilot/manifest.jsonl \
  --captions data/processed/pilot/captions.jsonl \
  --splits data/processed/pilot/splits \
  --model-dir checkpoints/clip-vit-base-patch32 --revision PINNED_40_HEX_COMMIT \
  --device cuda --gpu-approved --precision fp16 \
  --batch-size 16 --gradient-accumulation 2 --epochs 3 --max-steps 150 \
  --rank 4 --alpha 8 --learning-rate 0.0001 --patience 2 \
  --output results/clip/pilot-001
```

resume은 같은 인자에 `--resume results/clip/pilot-001/checkpoint-000050`, 새 output, 더 큰 max_steps/epochs를 지정한다. 모델/adapter 경로는 checkpoint에서 결정한다. 새 데이터로 이어 학습하는 기능은 지원하지 않는다. 24GB GPU를 목표로 하지만 실제 메모리는 미측정이다. frozen weights도 메모리를 사용하며 vision activation과 batch×batch logits, fp32 master LoRA/optimizer, mixed precision 임시 tensors가 추가된다. peak VRAM은 CUDA 실행 때 `torch.cuda.max_memory_allocated()`로 기록하고 reserved/system 메모리와 구분한다. 비용은 실행자 청구 로그 없이는 null이다.

## 재색인과 검색

동일 held-out test split으로 base와 adapter index를 각각 **전부** 계산한다. gallery 전체가 train으로부터 ID/group/SHA로 분리되었음을 확인하고 adapter의 저장된 training identity도 다시 대조한다. base index를 adapter 결과로 이름만 바꾸는 경로는 없다. demo role은 별도이며 평가 CLI가 거절한다.

```bash
# MODEL_ARGS: --model-dir <local CLIP> --revision <pinned commit>
# DATA_ARGS: --manifest <manifest> --captions <captions> --splits <splits directory>
.venv/bin/python scripts/build_gallery.py $MODEL_ARGS $DATA_ARGS --split test --output indexes/base-test
.venv/bin/python scripts/build_gallery.py $MODEL_ARGS $DATA_ARGS \
  --adapter results/clip/pilot-001/checkpoint-000150/adapter --split test --output indexes/lora-test
.venv/bin/python scripts/search_styles.py $MODEL_ARGS --index indexes/base-test \
  --query 'Soft warm light, pale stone surface, minimal composition' --output results/base-query.json
```

위 `$MODEL_ARGS`/`$DATA_ARGS`는 설명용 표기다. 실제 shell에서는 각 인자를 직접 입력한다. CPU mock CLI는 `--mock --seed 42`와 smoke의 fixture 경로를 사용한다. base에는 adapter를 생략하고 LoRA 검색에는 해당 index와 같은 adapter를 지정한다. embeddings.npy는 float32 N×512, row/ID/metadata 순서, 정규화와 파일 hash를 검사한다. 모델/revision/processor/preprocessing/adapter가 다르거나 이미지 경로가 없으면 명시적 오류다. query dot product descending, 동점 image_id ascending이며 Vector DB는 사용하지 않는다.

공개 `retrieve_styles(style_query, top_k, index_path, model_paths)`는 실제 존재하는 Path를 가진 SearchResult를 반환한다. ModelPaths에 local_base_dir를 지정한다. 내부 서비스 캐시는 동일 immutable 모델 1개만 유지하고, API `search(bundle, ...)`는 caller가 bundle 수명을 직접 관리할 수 있게 한다.

## 사람 평가

```bash
.venv/bin/python scripts/make_eval_pool.py --templates --count 50 --output results/human-query-template
# 평가자가 queries.jsonl의 text_en/author_id를 직접 작성한 뒤:
.venv/bin/python scripts/search_styles.py $MODEL_ARGS --index indexes/base-test \
  --queries results/human-query-template/queries.jsonl --output results/base-results.json
.venv/bin/python scripts/search_styles.py $MODEL_ARGS \
  --adapter results/clip/pilot-001/checkpoint-000150/adapter --index indexes/lora-test \
  --queries results/human-query-template/queries.jsonl --output results/lora-results.json
.venv/bin/python scripts/make_eval_pool.py \
  --queries results/human-query-template/queries.jsonl \
  --base-results results/base-results.json --lora-results results/lora-results.json --output results/human-pool
# 평가자가 ratings.csv의 annotator_id / grade / notes를 작성한 뒤:
.venv/bin/python scripts/evaluate_retrieval.py \
  --queries results/human-query-template/queries.jsonl --labels results/human-pool/ratings.csv \
  --base-results results/base-results.json --lora-results results/lora-results.json \
  --output results/retrieval_metrics.json
```

50개 template는 **빈 칸**이며 작성 전 validator가 거절한다. Qwen 캡션/모델 점수로 자동 채우지 않는다. 10개는 category_cross=true로 표시한다. 평가자가 서로 다른 제품 종류에서도 배경 스타일이 맞는지 notes로 검토한다. 이 subset의 지표와 인원/사례 검토를 분리하며 category_cross 태그만으로 편향 해소를 주장하지 않는다. pool은 양쪽 Top-5 합집합을 seed로 섞고 모델명/순위/점수를 숨긴 CSV다. 별도 provenance JSON으로 원래 runs를 연결한다.

grade 0/1/2의 기준은 template instructions.md에 있다. blank는 unjudged, 중복 query ID/정규화 text 및 `(query,image,annotator)`는 오류다. 판정이 불일치하면 `annotator_id=adjudicated` 행이 필요하다. P@5 분모는 5, relevant는 grade≥1. nDCG gain=`2**grade-1`, discount=`log2(rank+1)`, IDCG는 **고정 judged pool**의 상위 5개다. unjudged는 0 기여로 계산하되 coverage를 공개하고 라벨이 전혀 없는 query는 macro에서 빼며 수를 보고한다. 0-IDCG는 null로 제외한다. paired-query bootstrap은 유효 질의가 2개 이상일 때만 계산하며 작은 표본의 CI는 품질 보장이 아니다. 미완성 pool은 gallery 전체의 완전 평가가 아니다.

baseline/LoRA model family/revision/processor/preprocessing/split/ID 순서/metadata/query/sorting 일치를 강제한다. 인간 labels가 없으면 metrics=null/BLOCKED다. [추적되는 예시](../tests/fixtures/retrieval_metrics.example.json)와 `results/retrieval_metrics.json`은 현재 null인 schema 예시이며 실측 성능표가 아니다.

## 공식 API 근거

- [Transformers CLIP 문서](https://huggingface.co/docs/transformers/en/model_doc/clip): projected image/text features, CLIPProcessor.
- [OpenAI CLIP ViT-B/32 config](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json): projection_dim=512와 max_position_embeddings=77. 이는 문서 근거이며 실제 pretrained weights 실행 측정은 아직 없다.
- [PEFT LoRA reference](https://huggingface.co/docs/peft/v0.21.0/en/package_reference/lora): target_modules 정규식, PEFT 저장/로드. 설치된 0.21.2에서 tiny CLIP 객체에 실제 적용·저장·재로드를 검증했다.
- [PyTorch 2.15 AMP](https://docs.pytorch.org/docs/2.15/amp.html): autocast와 GradScaler. CPU fp32는 실제 검증했고 CUDA AMP는 코드 준비 상태다.
