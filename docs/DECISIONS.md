# 결정 로그

형식: 날짜 · ID · 결정 · 이유/근거 · 상태. 변경 시 이전 결정을 지우지 않고 후속 ID와 실제 근거를 추가한다.

- 2026-11-10 · ADR-001 · 기존 저장소를 유지한다. 최초 README는 제목 한 줄(`CLIP-Based Ad Style Retrieval`)뿐이었고 설계 충돌은 없었다. 제목을 보존해 사용법을 덧붙인다. 기존 prompts와 .gitkeep는 보존한다. Accepted.
- 2026-11-10 · ADR-002 · 문서/계약/4 repo skills를 먼저 만들고 CPU 검증한다. 사용자 Prompt 0 요구. 중단 후 사용자 요청으로 미완료 setup과 Phase 1을 이어 진행하며 Phase 2는 시작하지 않는다. Accepted.
- 2026-11-10 · ADR-003 · manifest는 안전하게 추출한 저장소 상대 POSIX 경로만 사용한다. ZIP member는 별도 provenance다. 외부 원본 ZIP은 입력 가능하나 학습 파일은 저장소 안의 추출본을 가리킨다. traversal/symlink/동일 ID 충돌을 명시적으로 거절한다. Accepted.
- 2026-11-10 · ADR-004 · 실제 bg60k_info.txt 샘플이 없으므로 실제 파서를 추측하지 않는다. 명시적 normalized CSV/JSON 입력과 합성 metadata로 CPU 구현을 검증하고, 실물 포맷 adapter는 샘플 검토 전 BLOCKED다. Accepted.
- 2026-11-10 · ADR-005 · frozen CLIP text + vision attention q_proj/v_proj LoRA, 정규화 NumPy 검색, 재색인. Qwen/SD/IP-Adapter는 frozen; vector DB와 SDXL 변경은 범위 밖이다. Prompt 0/3 근거. Accepted.
- 2026-11-10 · ADR-006 · Qwen 영어 스타일 캡션은 noisy pseudo-label, 평가 정답은 human labels. mock은 필드와 경로로 구분하며 기본 학습 split에 제외한다. held-out 평가와 demo gallery 분리. Accepted.
- 2026-11-10 · ADR-007 · 독립 loss/모델 구현은 후속 단계. 현재는 CPU 데이터와 문서 계약만 검증하며 실제 fine-tuning/생성/개선 주장을 하지 않는다. Accepted.
- 2026-11-10 · ADR-008 · repo skill는 `.agents/skills/<name>/SKILL.md`, name/description YAML과 적용/제외 조건을 갖춘다. 공식 [Build skills](https://learn.chatgpt.com/docs/build-skills)를 확인했고 이번 재개 세션의 사용 가능 skills 목록에 네 이름과 경로가 실제 표시되었다. 발견 근거는 SETUP_VERIFICATION(문서 삭제됨 · git 기록 참조). Accepted.

- 2026-11-11 · ADR-009 · CPU 데이터 구현과 40장 합성 smoke 완료. 실제 dataset/모델은 미실행. 검수 CSV는 재실행 시 사람 판단을 보존하고, 파생 report와 입력 파일의 경로 충돌을 쓰기 전에 거절한다. 회귀 테스트 근거는 SETUP_VERIFICATION. Accepted.

- 2026-11-11 · ADR-010 · Phase 2 요청으로 generation 모듈/CPU smoke를 구현한다. BG60K imgs_4/metadata 신규 제공을 발견했으나 이번에는 한 장만 참조 파일로 사용한다. 사용자 제공 `data/demo/product_test.png`는 제품 입력으로 분리한다. CPU rembg 경량 u2netp(4,574,861 bytes)는 요청된 배경 제거를 위해 준비하되 SD/IP 대형 가중치와 GPU는 미승인 상태로 유지한다. Accepted.

- 2026-11-11 · ADR-011 · 사용자 가방의 rembg 결과에서 내부 대부분이 alpha 254로 관측되었다. confidence≤5를 0, ≥250을 255로 보정하여 불투명 내부를 보존하며, 사용자 mask/RGBA alpha는 그대로 둔다. 회귀 테스트와 실제 제품 재실행에서 내부 48,187 픽셀 RGB 차이 0을 확인했다. 이 보정은 분할 품질 보장이 아니다. Accepted.

- 2026-11-11 · ADR-012 · 사용자 Phase 3 요청으로 CLIP/검색/평가를 구현한다. 기존 ADR-007의 후속 단계 보류를 CPU 구현 범위에서 해제하되 pretrained 학습/GPU/성능 개선은 미실행으로 유지한다. 20장 synthetic + 실제 tiny CLIP/PEFT autograd 검증이며 pretrained weights를 받지 않는다. Accepted.
- 2026-11-11 · ADR-013 · vision attention 객체에서 q/v 전체 경로를 발견한 뒤 regex로 PEFT를 주입한다. text/base/projection/logit_scale은 동결하고, 온도는 고정한다. repeated caption/duplicate group의 negative 제외와 human-reviewed style relation 기반 multi-positive를 별도 옵션으로 두며 Qwen pseudo-caption을 relevance truth로 변환하지 않는다. Accepted.
- 2026-11-11 · ADR-014 · adapter에 training IDs/groups/SHA 및 split fingerprint를 저장해 gallery를 test로 재표기한 누수도 차단한다. 전체 재색인·파일 checksum·row order·model/processor/preprocessing/adapter provenance를 강제한다. CPU failure→regression evidence는 PLANS Phase 3 기록. Accepted.
- 2026-11-11 · ADR-015 · 사람 query 50개는 빈 template, pool은 Base/LoRA Top-5 합집합을 모델/순위 비공개 CSV로 제공한다. 분모5/고정 judged pool IDCG/coverage/0-IDCG null, 판정 불일치 adjudication, paired-query CI로 평가한다. labels가 없으면 BLOCKED/null. 카테고리 교차 스타일 판단은 별도 human notes와 subset 지표를 요구한다. Accepted.
- 2026-11-11 · ADR-016 · CPU fp32 mock과 승인된 CUDA 1.5K~3K pilot만 허용하고 MPS/실모델 CUDA AMP는 NOT_TESTED로 기록한다. checkpoint는 optimizer 경계에서 저장하고 epoch 중간의 진단 validation은 early-stop counter를 진행하지 않아 resume 의미를 보존한다. 연속 실행과 resumed weights 동일성을 CPU로 확인했다. Accepted.

- 2026-11-12 · ADR-017 · Phase 4는 기존 B/C 공개 API를 D의 DemoService와 Gradio 이벤트로 연결한다. 학습 코드를 재설계/호출하지 않고 기존 mock adapter/index를 재사용해 브라우저 E2E를 검증했다. 모델 연산은 직렬화하며 검색/생성 버튼을 분리한다. Accepted.
- 2026-11-12 · ADR-018 · 실제 reference UI는 현 runtime/SD/IP revision 및 파일 hash와 일치하는 REAL/GO smoke가 있어야 활성화한다. CPU diagnostic wiring은 명시적 MOCK mode에만 제공하고 다운로드에도 외부 배너를 붙인다. fallback은 checkbox 승인 시 별도 experiment_group=fallback_text_only로 기록한다. Accepted.
- 2026-11-12 · ADR-019 · 모델/인덱스 경로는 operator config, 사용자는 업로드 파일과 결과 순번만 전달한다. upload cache 안의 실제 경로/크기/형식, index membership/선택 파일 SHA를 검사한다. shared URL과 image share 버튼을 제공하지 않고 전용 outputs만 다운로드 허용한다. 브라우저 403 검사 통과. Accepted.
- 2026-11-12 · ADR-020 · UI 호환성 때문에 Pillow13→12.3, Gradio6.17.3을 채택하고 이전 ML stack은 유지했다. 역사적 constraints를 덮지 않고 demo-cpu-tested.txt를 추가했으며 전체 104개 테스트를 재검증했다. 이 변경은 학습 설계 변경이 아니다. Accepted.

- 2026-11-12 · ADR-021 · 수령 계약을 imgs_4+imgs_9/12,658 후보, Qwen5필드/bare ID v2로 버전 분리한다. v1 reader/원본을 보존하고 explicit import만 새 파일에 변환하며 split/index 재생성을 요구한다. 실제 tokenizer 파일/revision/checksum이 없으면 77-token 검사는 BLOCKED다. pilot은 기존 train의 whole group만 제한하며 학습 알고리즘은 유지한다. CPU/브라우저 검증 및 실제 데이터·GPU 미검증 근거는 REAL_DATA_READINESS. Accepted.
- 2026-11-12 · ADR-022 · 한국어 질의는 CLIP text encoder(영어, frozen)를 바꾸지 않고 검색 전 번역한다. 번역기는 캡셔닝과 같은 로컬 Qwen/Qwen3-VL-4B-Instruct `ebb281ec…`(다운로드 없음, greedy, 입력별 cache)이며 demo config의 translation_model/revision이 있을 때만 켠다. 없으면 기존처럼 한글을 거절한다. 번역 결과는 기존 English validate_query를 다시 통과해야 하고, 생성 프롬프트도 같은 번역문을 쓴다. 원문에 없는 세부를 덧붙이지 않도록 faithful 번역 프롬프트를 쓴다. 번역 품질/검색 품질은 사람 평가 NOT_DONE. Accepted.
- 2026-11-12 · ADR-023 · SD1.5 inpainting repo `8a4288a7…`의 safetensors는 fp16 variant만 있다. 로더(use_safetensors=True, variant 없음)를 바꾸지 않고 로컬 checkpoint에서 `*.fp16.safetensors`를 기본 이름으로 바꿨으며 원본 이름과 SHA를 adstyle_source.json에 기록했다. 추론 dtype도 fp16이라 수치 차이는 없다. Accepted.
- 2026-11-13 · ADR-024 · 실제 학습 행 상한을 TrainConfig.max_train_rows(기본 3000)로 분리했다. 기본 동작은 기존 1.5K~3K pilot gate와 동일하고, 전체 train 학습은 `--max-train-rows`를 명시할 때만 허용한다. 이 값은 학습 동작이 아닌 허용 범위이므로 resume contract에서 제외해 기존 pilot checkpoint와 호환한다. 사용자 요청으로 train 10,126장 전체 학습(qwen-full-001)에 사용. 근거 [CLIP_FULL_001](CLIP_FULL_001.md). Accepted.
- 2026-11-13 · ADR-025 · 배치 16/64/128 비교에서 최종 proxy test R@5가 0.666~0.667로 같아, in-batch negative 수는 현재 정체의 원인이 아니라고 판단했다. 같은 성능에 학습이 가장 짧은 batch128·lr2e-4를 이후 기본 후보로 둔다. 다음 개선은 데이터 확대 또는 LoRA rank이며, proxy 상한 여부는 사람 평가로 확인한다. 근거 [CLIP_BATCH_001](CLIP_BATCH_001.md). Accepted.
- 2026-11-13 · ADR-026 · batch128 설정에서 LoRA rank 4/8/16을 비교했다. val R@5 최고 checkpoint 기준 test R@5는 0.667/0.664/0.681로, r16이 오차 한 단위(약 1.4%p) 정도 좋고 더 빨리 수렴하며 추가 비용은 거의 없다. 이후 기본 후보를 r16 α32(target은 q/v 고정)로 둔다. 용량에서 얻는 이득이 작으므로 다음 개선 축은 데이터 확대와 사람 평가다. 근거 [CLIP_RANK_001](CLIP_RANK_001.md). Accepted.
- 2026-11-13 · ADR-027 · BG60K 나머지 8개 묶음(50,638장)을 같은 Qwen 캡셔너로 라벨링해 train을 60,145장으로 늘렸다. val/test는 고정하고, held-out과 SHA 또는 pHash≤4로 겹치는 새 그룹(316개)은 제외했다. r16·batch128 기준 test R@5는 1만 0.681 → 2만 0.703 → 4만 0.733 → 6만 0.724~0.738로, 4만 이후 포화한다. 기본 후보는 60k step 938(val 기준 선택)이며 사람 평가로 확정한다. 근거 [CLIP_DATA_001](CLIP_DATA_001.md). Accepted.
- 2026-11-13 · ADR-028 · 데모에서 학습 버전별 검색을 비교할 수 있도록 demo config에 `search_versions`(name, label, index_path, model_paths, baseline)를 추가했다. 모든 버전은 같은 test 1,266장을 각자의 adapter로 다시 embedding한 index를 쓴다. 버전 전환 시 검색 모델 cache를 비우고, 다른 버전의 SearchSession으로 선택·생성하면 거절한다. adapter 없는 원본 CLIP은 `baseline: true`일 때만 허용한다. 경로는 config에서만 정한다. 수치 근거는 exp/clip-full-train의 CLIP_DATA_001. Accepted.
- 2026-11-16 · ADR-029 · 웹 프론트 M4KE-boaz/Front 연동을 위해 `DemoService`를 감싼 FastAPI REST 층(`src/adstyle/demo/api.py`, 실행 `server.py`)을 추가했다. 새 의존성 없음(Gradio가 이미 FastAPI/uvicorn/python-multipart를 포함). 검색 세션은 서버 메모리(최근 64개)에 두고 클라이언트에는 opaque ID와 순번만 준다. CORS는 localhost/127.0.0.1만 기본 허용, `--front-dir`로 Front를 같은 출처에서 제공한다. 산출물은 run_id 정규식과 파일명 화이트리스트로만 제공한다. 근거 [WEB_FRONT](WEB_FRONT.md). Accepted.
- 2026-11-17 · ADR-030 · 프로젝트 소유자 결정으로 `exp/demo-ko-generation`의 main merge 금지(2026-11-12)를 해제했다. 데모·번역·생성·웹 API·버전 비교 기능과 학습 실험(exp/clip-full-train), 평가 요약을 main으로 PR한다. 질의 기본 언어는 English only를 유지하고, 한국어 번역과 실제 생성은 각각 config와 `--gpu-approved`가 있을 때만 켜진다. 근거 [BRANCH_POLICY](BRANCH_POLICY.md). Accepted.
- 2026-11-20 · ADR-031 · `feat/qwen-captioning`(실제 BG60K 캡션을 만든 Qwen 캡셔너, `bg60k-style-v2`)은 main과 초기(`a9bf0fe`)에 갈라져 캡션 스키마·manifest·split·captioner 10개 파일 38곳이 충돌했다. 학습·검색에 쓰인 main의 캡션 계약(`adstyle.caption`)을 바꾸지 않기 위해 브랜치를 병합하지 않고, 캡셔너를 독립 패키지 `adstyle.caption_v2`(schema·qwen_captioner·validate)와 `scripts/*_v2.py`로 들여왔다. 보조 스크립트·문서(QWEN_CAPTIONING_RUNBOOK, CAPTION_FORMAT_COMPARISON)·테스트(33개)는 import만 바꿨다. 브랜치의 build_manifest/split/inspect 변경은 들여오지 않았다(main은 import_qwen_data 경로 사용). Accepted.
