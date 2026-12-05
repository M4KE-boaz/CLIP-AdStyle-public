# 데이터 계약 v1.0.0

이 문서는 모듈 간 파일 형식의 기준이다. Phase 1 manifest/captions/split과 Phase 2 generation, Phase 3 index/evaluation의 CPU 구현이 이 계약을 따른다. JSONL은 UTF-8, 한 줄 한 객체, 빈 파일 허용(실행 보고서는 0행 이유 명시), 중복 image_id 금지다. JSON의 NaN/Infinity는 허용하지 않는다. 알 수 없는 값은 명시된 nullable 필드의 null 또는 스타일 속성의 `unknown`으로 표현한다.

## 공통·경로·provenance

모든 데이터 레코드에 `schema_version:string = "1.0.0"`, `is_mock:boolean`이 필요하다. image_id는 `bg60k/<파일 stem>`이며 BG1K와 혼합하지 않는다. mock도 API 형태를 테스트하기 위해 같은 namespace를 쓰지만 `is_mock=true`와 `results/mock_data/` 경로로 구분한다. 실제 학습에는 기본 제외한다.

`image_path`, `mask_path`는 저장소 루트 기준 POSIX 상대경로다. ZIP URI/절대경로/`..`/symlink 탈출은 학습 이미지 경로로 금지한다. 원본 ZIP 입력은 외부 경로도 가능하며 `zip_source`는 provenance 문자열이다. 원본을 수정하지 않고 안전 추출한 파일만 소비한다. artifact 예시 파일의 image_path는 설명용이며 실제 이미지가 포함되었다고 주장하지 않는다.

## Manifest JSONL

| 필드 | 정확한 타입/의미 |
|---|---|
| schema_version, is_mock | 위 공통 필드 |
| dataset_id | string, `bg60k` |
| image_id | string, 유일한 namespace ID |
| image_path | string, 안전하게 추출한 파일 상대경로 (excluded면 파일 미존재 가능) |
| mask_path | string 또는 null |
| category | string 또는 null; 누락 metadata는 제외 사유가 아님 |
| zip_source, zip_member | string; 원본 ZIP 경로와 내부 member 이름 |
| width, height | integer 또는 null; valid면 양수, EXIF 적용 후 크기 |
| sha256 | string(64 hex) 또는 null; 원본 이미지 bytes hash |
| phash | string(16 hex) 또는 null; `numpy-dct-v1`: 32×32 grayscale DCT의 저주파 8×8 해시 (타 라이브러리와 동일성 미보장) |
| duplicate_group_id | string 또는 null; valid면 `group/<digest>` |
| status | `valid` 또는 `excluded` |
| exclusion_reason | string 또는 null; excluded면 비어 있지 않은 이유 |
| mask_polarity | `unknown`, `white_product`, `black_product` |
| mask_status | `missing`, `duplicate_id`, `unverified`, `size_mismatch`, `invalid` |

valid 이미지에도 mask가 없거나 검증되지 않을 수 있다. full-image 처리는 가능하지만 배경 전용 전처리는 검수된 polarity가 필요하다. 같은 SHA 또는 pHash Hamming threshold 이내 후보, 명시적 광고 시리즈 그룹을 union하여 split 누수를 막는다. pHash는 후보 그룹이며 자동 삭제 근거가 아니다. threshold/제외 목록/시리즈 매핑/ZIP audit을 manifest report와 함께 보존한다. 동일 ID 다른 경로는 하나의 excluded 레코드와 audit 충돌 근거로 남긴다.

normalized metadata 입력은 CSV의 정확한 `image_id,category` header 또는 JSON `{image_id: category|null}`다. 실제 `bg60k_info.txt`는 샘플 확인 후 별도 변환/파서 검증이 필요하다. 이 normalized 형식을 실제 BG60K 원본 형식으로 주장하지 않는다.

## Captions JSONL

| 필드 | 정확한 타입/의미 |
|---|---|
| schema_version, is_mock, image_id | 공통/version 및 manifest join key |
| palette, lighting, setting, background_material, composition, mood | 각각 string; 보이지 않으면 `unknown` |
| style_caption_en | string; valid면 빈 값 불가, 영어 배경 스타일 설명 |
| model_id | string; real은 `Qwen/Qwen3-VL-4B-Instruct`, mock은 별도 식별자 |
| model_revision | string; real은 로컬 검증한 고정 revision, mock은 명시적 mock revision |
| caption_prompt_version | string; 프롬프트 변경 시 version 갱신 |
| timestamp | string; timezone 포함 ISO-8601 |
| status | `valid` 또는 `error` |
| error_reason | string 또는 null; valid면 null, error면 이유 |

Qwen은 frozen이며 pseudo-label은 정답이 아니다. file 내 mock/real 혼합 금지. 같은 image_id의 성공 결과는 재시작 시 건너뛰고 실패는 제한적으로 재시도한다. 중간 쓰기 손상은 명시적으로 복구하거나 실패시키며 조용히 무시하지 않는다. QC CSV는 `image_id,judgment,error_type,notes`를 사람이 채우며, 200~300장 표본을 목표로 하되 작은 파일럿은 가능한 수만 제공한다. 판단 예: accept/reject/needs_review, 오류 유형 예: product_identity/hallucination/language/missing_style.

## Splits JSONL

각 train/val/test 파일 필드: `schema_version:string`, `is_mock:boolean`, `image_id:string`, `duplicate_group_id:string`, `split:train|val|test`, `seed:integer`, `manifest_sha256:string(64 hex)`, `captions_sha256:string(64 hex)`.
입력 manifest와 caption은 각각 ID unique여야 한다. valid + schema-valid caption + 존재하는 안전 image_path만 eligible이다. 기본은 mock 제외, CPU smoke에서만 명시적 `--allow-mock` 사용. split 사이 ID/group/SHA 교차 금지. seed에 따른 정렬/그룹 shuffle과 row deficit 배정, 실제 비율·category 분포·제외 개수를 보고한다. 기본 80/10/10은 목표 비율이며 그룹 크기 때문에 달라질 수 있다. category stratification은 현재 미구현이다.

## Evaluation (Phase 3 계약)

`queries.jsonl`: schema_version, is_mock, query_id:string(unique), text_en:string(nonempty), author_id:string(pseudonym), source:`human`|`synthetic`, query_version:string, category_cross:boolean.
`labels.jsonl`: schema_version, is_mock, query_id:string, image_id:string, annotator_id:string, grade:integer(0/1/2) 또는 null(unjudged), notes:string, label_version:string. `(query_id,image_id,annotator_id)` unique. pooled 후보의 모델/순위는 annotator에게 가린다. 다수 평가 불일치는 사람이 adjudicate한 최종 grade를 별도 기록하고 자동 평균 반올림하지 않는다.

P@5는 grade>=1을 relevant로 하여 relevant count/5. nDCG@5는 gain=`2**grade-1`, discount=`log2(rank+1)`; IDCG는 해당 query의 고정된 judged pool에서 최적 5개를 사용한다. 5개 미만 반환은 남은 순위를 0으로 계산한다. unjudged는 0과 구분하여 coverage를 함께 보고하고 불완전 pool에 한정된 보수적 계산에서만 0 기여로 처리한다. IDCG=0인 query는 nDCG=null, macro 평균 제외 및 제외 수 공개. baseline/LoRA 양쪽 동일 query·pool·gallery·processor·sorting 조건을 고정한다. 실제 human labels가 없으면 지표 측정 완료를 주장하지 않는다.

## Embedding index (Phase 3 계약)

한 디렉터리에 `embeddings.npy`, `image_ids.json`, `metadata.jsonl`, `index_meta.json`을 저장한다.

- embeddings: float32 `(N,D)`, finite, 각 행 L2 norm≈1 (atol=1e-5). D는 checkpoint에서 실측(예상 512). pickle 불가.
- image_ids: 길이 N의 unique string 배열, i번째 값이 embeddings i번째 행의 ID.
- metadata 각 행: schema_version, is_mock, image_id:string, image_path:string, category:string|null, duplicate_group_id:string. 순서 동일.
- index_meta 필수: schema_version:string, is_mock:boolean, index_id:string, base_model_id:string, base_model_revision:string, adapter_sha256:string|null(base일 때), processor_revision:string, preprocessing:object, embedding_dim:integer, row_count:integer, dtype:`float32`, normalized:true, gallery_role:`evaluation`|`demo`, gallery_split:`test`|`val`|`mixed_demo`, manifest_sha256:string, split_sha256:string, embeddings_sha256:string, image_ids_sha256:string, metadata_sha256:string, created_at:string(ISO-8601).
- evaluation gallery는 train group과 분리. query embedding은 동일 frozen CLIP text/processor를 사용한다. score 내림차순, 동점 ID 오름차순. adapter 변경 후 gallery 전체 재임베딩 필수.

## 실험·생성 기록 (후속 단계)

run manifest: schema_version:string, run_id:string, mode:REAL|CPU_MOCK, code_commit:string, code_dirty:boolean, seed:integer, config:object, config_sha256:string, environment:object(Python/OS/package versions), data_hashes:object, model_revisions:object, adapter_sha256:string|null, started_at:string, finished_at:string|null, elapsed_seconds:number|null, peak_vram_mb:number|null, cost_krw:number|null, status:PASS|FAIL|NOT_RUN|BLOCKED. 미측정은 null이다.
생성 metadata에는 product_sha256/reference_sha256:string|null, effective_mode:text_only|reference, placement:object, mask_polarity:string, seed/steps:int, adapter_scale/guidance:float, model revision/weight/image_encoder, fallback_reason:string|null을 추가한다. 참조 이미지 bytes와 모델 ID를 추적하며 검색 embedding은 생성 입력이 아니다.

## 예시와 변경 규칙

실행에서 얻은 작은 mock 예시는 [contract_examples.json](../tests/fixtures/contract_examples.json)에 저장한다. 모든 예시는 `is_mock=true`이고 실제 학습/성능 근거가 아니다. 기본 타입을 바꾸는 변경은 major, optional 필드 추가는 minor, 설명/버그 보정은 patch를 올린다. consumer는 지원하지 않는 version과 잘못된 필수 필드를 거절한다. 현재 caption 스키마는 추가 필드도 거절하므로 필드 추가 시 스키마와 consumer를 함께 갱신한다. 데이터/프롬프트/그룹 변경 시 새 manifest·split hash를 만들고 [DECISIONS](DECISIONS.md)에 이유를 기록한다.

## Phase 3 실행 artifact 보충

기존 v1 필수 타입은 유지한다. index의 추가 provenance 필드는 `base_config_sha256`, `base_files_sha256`(mock은 null), `captions_sha256`, `all_splits_sha256`, `sorting`, `training_identity`(base는 null)다. 엄격한 구현은 자신이 생성한 model/split fingerprint도 비교한다. adapter의 `adstyle_adapter.json`에는 model provenance, 실제 weight/config SHA와 `training_identity`를 저장한다. training identity는 train image IDs/group IDs/image SHA 및 split source hash이며 평가 gallery와 교차할 수 없다. 모델 폴더 `adstyle_source.json`은 승인된 checkpoint의 model_id/revision/files mapping을 보존한다.

검색 batch JSON은 schema_version/is_mock/queries_sha256/index_meta/image_ids/rankings를 가진다. query hash는 JSON 객체 배열을 정렬 key 직렬화한 SHA256다. rankings는 query_id별 `{rank,image_id,image_path,score}` 배열이다. 비교기는 동일 gallery/query/model/processor/preprocessing/sorting을 검증한다. 누락 질의·중복 결과·순위 불일치는 오류다.

평가 JSON은 status=REAL|CPU_MOCK|BLOCKED, is_mock, queries/labels hash, 양쪽 index_meta, policy, metrics, per_query, bootstrap, limitations를 기록한다. labels가 없으면 metrics=null이다. [예시 schema 값](../tests/fixtures/retrieval_metrics.example.json)은 미실행 상태이며 결과 수치를 만들지 않는다. 한 query에 여러 판정이 불일치하면 annotator_id=adjudicated의 명시적 최종 grade를 요구한다. 전혀 판정되지 않은 query는 macro에서 제외하고 수를 공개한다.

`--style-relations`는 image_id/style_group/human_reviewed=true/evidence의 별도 검토 JSONL이다. 이 관계는 loss 옵션의 연구 가정이며 검색 relevance 정답으로 재사용하지 않는다.

## UI 실행 artifact

`configs/demo.json` schema_version=1.0.0은 mock/index_path/model_paths/rembg_model/sd_dir/sd_revision/ip_dir/ip_revision/reference_validation/output_dir/upload_dir를 가진 operator 설정이다. 자동 다운로드·training 옵션은 없다. GPU 승인 여부는 별도 실행 인자로만 기록한다.

생성 metadata의 기존 필수 계약에 UI provenance를 함께 기록한다: workflow_status, segmentation_status, input_pixels_sha256, search_status/search_index_sha256, selected_image_id, reference_file_sha256/reference_file_path, experiment_group, config_sha256, code_commit/code_dirty, pixel_preservation_scope. `experiment_group`은 reference/text_only/fallback_text_only를 구분한다. 기존 generation is_mock/status/effective_mode/fallback_reason을 덮어 성공으로 바꾸지 않는다.

server-side SearchSession은 검색한 query와 hit별 실제 file SHA를 고정한다. index/model/adapter mismatch 또는 선택 파일 변경 시 재검색 오류다. 다운로드는 UUID 경로의 PNG/JSON이며 raw 합성 `result.png`와 외부 MOCK 배너를 추가한 `CPU_MOCK_preview.png`를 구분한다. 배너가 포함된 preview는 높이544, 검증 대상 raw canvas/result는512×512다. 실제 foreground 픽셀 검사는 raw 결과에 수행한다.
