# 데이터 계약 v2.0.0 — v1 호환 유지

현재 대상은 **imgs_4 + imgs_9, 사용자 지정 후보 12,658장**이다. 실제 수령/감사 개수와 별도 기록한다. 생성 모델은 `Qwen/Qwen3-VL-4B-Instruct`, CLIP 학습 텍스트는 `style_caption_en`이다. 이미지 경로·카테고리는 Manifest에만 관리한다.

## 공통 규칙

- v2 Manifest/Captions/Splits/Index의 `schema_version`은 `2.0.0`. ID는 `"4"`, `"14"`처럼 확장자 없는 문자열이다. 숫자 타입, `bg60k/4`, `4.png`, 경로 문자열은 v2에서 거절한다. 선행 0은 보존한다.
- `is_mock:boolean`은 Python에서 기록한다. 실제 학습의 기본값은 mock 제외다. JSONL은 UTF-8, 한 줄 한 객체, ID unique, NaN/Infinity 금지다.
- 파일 내 버전 혼합 및 manifest/caption/split 버전 불일치는 거절한다. 소비자는 v1/v2를 지원하지만 ID를 조용히 합치지 않는다.
- 파일 경로는 저장소 상대 POSIX. 절대경로/`..`/symlink 탈출 금지. 원본 자료는 보존하고 파생 v2 파일은 새 경로에 쓴다.

## Qwen 출력과 Python 메타데이터

Qwen이 생성하는 필드는 **다섯 개의 nonempty string**뿐이다:

```json
{"palette":"warm beige","lighting":"soft side light","background":"pale stone studio","composition":"centered with negative space","style_caption_en":"Warm minimal studio with soft side lighting and pale stone."}
```

파일의 `image_id`와 아래 메타데이터는 Python이 붙인다. Qwen이 모델 버전·오류 상태·파일 경로를 생성하게 하지 않는다. 수령 raw JSONL은 `image_id` + 위 다섯 필드로 구성하며 metadata sidecar로 import한다. 이미 canonical v2인 JSONL에는 다음 필드가 모두 있어야 한다.

| Python 필드 | 형식 |
|---|---|
| schema_version / is_mock / image_id | `2.0.0` / boolean / 확장자 없는 string |
| model_id / model_revision | real=`Qwen/Qwen3-VL-4B-Instruct` / pinned 40-hex commit |
| caption_prompt_version / timestamp | nonempty version string / timezone 포함 ISO8601 |
| status / error_reason | valid 또는 error / valid면 null, error면 nonempty string |

스타일·메타데이터 이외의 캡션 필드는 거절한다. error 레코드도 원본에 남기되 학습 preflight는 거절한다. 서로 다른 revision/prompt version을 한 실행에 섞지 않는다. v2 구조로 옮긴 v1 결과는 **원래 prompt version을 유지**한다.

스키마는 문장이 실제 이미지와 맞거나 영어 배경만 묘사함을 보장하지 않는다. 사람 QC가 필요하다. 수령 preflight는 빈 문장, 4,096자 초과, 한글 포함, 실제 CLIP tokenizer 기준 특수 토큰 포함 77 초과를 오류로 기록한다. 토크나이저 파일이 없으면 토큰 검사는 BLOCKED이며 단어 수 추정으로 대체하지 않는다. 학습기의 기존 truncate/log 기능은 유지하지만 실데이터 투입 전 초과 캡션을 검수한다.

## Manifest / Split

v1 Manifest 필드는 유지하고 version/ID 표현만 변경한다. 필수 필드: schema_version, is_mock, dataset_id=`bg60k`, image_id, image_path, mask_path, category, zip_source, zip_member, width, height, sha256, phash, duplicate_group_id, status, exclusion_reason, mask_polarity. nullable/형식은 [v1 상세](DATA_CONTRACT_V1.md)를 따른다. width/height는 EXIF 정규화 후 크기다. category는 unknown이면 null이다.

`build_manifest.py --schema-version 2.0.0`은 PNG ZIP 및 프로젝트 안의 기존 PNG 폴더를 받는다. 기존 폴더는 재압축/복사하지 않는다. `zip_source/zip_member`는 기존 필드명을 유지하며 폴더 입력일 때 source directory/상대 파일명이다. ZIP inventory 내부의 legacy namespace는 출력 경계에서만 변환한다. normalized category CSV(`image_id,category`) 또는 JSON의 키도 v2에서는 bare ID다. 원본 `bg60k_info.txt` 파서는 여전히 미구현이며 임의 추측하지 않는다.

Split 필드: schema_version, is_mock, image_id, duplicate_group_id, split(train/val/test), seed, manifest_sha256, captions_sha256. 모든 valid Manifest ID를 정확히 한 split에 배정한다. ID/group/SHA 누수, source hash 불일치, mock 혼입을 거절한다. pHash/광고 시리즈 그룹 자체의 적절성은 별도 upstream QC가 필요하다.

## Dataset / Search / Evaluation

Dataset은 manifest/caption/split을 같은 version/ID로 조인해 `style_caption_en`만 학습에 사용한다. 그룹 단위 `--train-limit 2000`은 기존 train 안에서 선택할 뿐 val/test를 옮기지 않으며 선택 ID hash를 기록한다. 실제 pilot의 1.5K~3K gate는 유지한다.

Index는 생성 Dataset과 같은 data version을 쓴다. embeddings.npy(float32, normalized N×512), image_ids.json, metadata.jsonl의 순서를 맞추고 모델/processor/adapter·source hash를 검증한다. v1 index는 계속 읽을 수 있다. v2 IDs를 v1 index/adapter provenance에 덮어쓰지 않는다.

Query/평가 run/생성/UI의 별도 구조 version은 기존 1.0.0을 유지한다. image_id는 해당 index의 문자열 ID를 그대로 참조한다. 동일 held-out gallery·사람 질의·relevance 0/1/2 정책, P@5/nDCG@5/coverage 규칙 및 generation metadata는 [이전 상세 계약](DATA_CONTRACT_V1.md)과 [ARCHITECTURE](ARCHITECTURE.md)를 따른다. 인간 labels 없이 실제 retrieval metrics를 보고하지 않는다.

## 마이그레이션

`import_qwen_data.py --migrate-legacy`만 v1→v2 변환을 허용한다. source 파일/기존 split/index는 수정하지 않는다. `bg60k/` prefix 제거, background=`setting: …; material: …`의 기계적 결합만 수행한다. `style_caption_en`은 unchanged, mood는 원본에 보존되며 새 필드에 추측하여 넣지 않는다. 변환 보고서에 source hash/정책을 남긴다. 실제 수령된 5필드 JSONL에는 이 기계적 매핑을 적용하지 않는다.

변환 뒤 **split/index 재생성이 필요**하다. v1 adapter는 기존 v1 gallery와 계속 사용할 수 있지만 새 v2 학습 provenance로 자동 변경하지 않는다. 새 출력 경로에서 ID 충돌·누락을 검사한다. [실데이터 수령 명령](QWEN_DELIVERY_READINESS.md)을 따른다.

### Qwen 담당자 브랜치의 수령 포맷

실제 전달 포맷 `bg60k-style-v2`는 다섯 스타일 필드와 동일 Python metadata를 가진다. `import_qwen_data.py --source-format qwen-v2`를 명시하면 **schema_version만** `2.0.0`으로 변환하고 원본·모든 문장·구조화 필드·model/prompt/timestamp를 보존한다. 기본 import는 알 수 없는 버전을 계속 거절한다. `bg60k-style-sentence-v1`은 이 변환에 넣을 수 없으며 별도 비교 원본으로 유지한다. 수령 파일의 image_path/category/group은 참고값이며 로컬 이미지로 만든 전체 Manifest를 사용한다.
