# Codex 실행 프롬프트 모음 — CLIP 광고 스타일 검색 및 이미지 생성

작성일: 2026-11-10 | 사용 방법: **PROMPT 0부터 5까지 같은 Codex 프로젝트/저장소에서 순서대로 붙여넣기**

> 프로젝트의 기존 `README.md`가 있다면 Codex 프로젝트 루트에 놓아도 된다. 단, 이 프롬프트의 **현재 설계와 충돌하는 과거 초안**(`AdStyle-RAG`, Vector DB 필수, Stable Diffusion 자체 fine-tuning 등)은 그대로 적용하지 말고 `docs/DECISIONS.md`에 차이를 기록하라.
>
> **중요:** 파일을 생성하는 Codex 작업을 직접 시작하는 지시문이다. 아래는 단순 설계 문서가 아니라 **다음 단계까지 실제 구현·검증하도록 위임하기 위한 프롬프트 6개**다. GPU, 대형 모델 다운로드, 유료 인스턴스 가동, 데이터 외부 전송, git push는 사전 승인 없이 실행하지 않는 것으로 설계했다.
>
> 현재 다운로드가 완료되지 않았어도 **CPU 전용 fixture로 코드·테스트를 먼저 개발**할 수 있어야 한다. 실물 다운로드/학습 성공을 가장하지 말 것.

---

## PROMPT 0 / 6 — 프로젝트 규칙, Claude Skills 대응 Codex Skills, 구현 계약과 실행 계획 구축

다음을 **Codex 프로젝트 루트**에서 입력한다. **이 단계는 개발 환경과 문서·계약을 먼저 확정하는 단계다.** 아직 전체 모델 코드를 구현하지 않는다.

```text
당신은 PyTorch·멀티모달 검색·이미지 생성 프로젝트를 담당하는 시니어 ML 엔지니어이자 Codex 개발 워크플로 설계자다.

[이번 턴의 명확한 목표]
현재 저장소를 조사하고 우리 BOAZ 4인 팀의 4주 미니프로젝트를 안정적으로 개발할 수 있도록 프로젝트 문서, 재사용 가능한 Codex Skills, 인터페이스 계약, 검증 체크리스트를 실제 파일로 구축하라. 단순 문서 설명을 채팅으로 출력하는 것이 아니라 저장소에 파일을 만들어야 한다. 이번 턴에는 전체 데이터·모델 구현을 시작하지 마라.

[프로젝트 기본 정보 — 다른 맥락 없이도 이해 가능해야 한다]
- 프로젝트명: CLIP-Based Ad Style Retrieval and Reference-Guided Image Generation.
- 한국어명: CLIP 기반 광고 스타일 검색 및 참조 이미지 기반 제품 광고 생성.
- 사용자 입력: 제품 사진 1장 + 광고 스타일/분위기 문장 (예: '고급스러운 검정 배경, 부드러운 금색 조명').
- 주요 출력: BG60K에서 스타일이 유사한 광고 이미지 Top-5, 선택한 참조 광고 이미지, 제품 외형을 보존한 새 광고 배경 이미지.
- 데이터: BG60K 광고 이미지 약 63,293장 전체 중 2개 이미지 ZIP (우선 후보 imgs_0 및 imgs_8)만 파일럿 대상. 실제 확보 전에는 약 12.6K를 추정 후보 수로만 표시한다. 별도 제품 마스크 ZIP(`masks_0`, `masks_8`)과 이미지 ID→카테고리 메타데이터 `bg60k_info.txt` 사용. 실제 ZIP 내용과 경로, 마스크 극성은 확인 전까지 미검증이다. BG60K는 광고 스타일 캡션을 제공하지 않으며, Qwen으로 만드는 캡션은 noisy pseudo-label이다. 만약 다른 ZIP이 이미 존재하면 기존 다운로드를 존중한다.
- 데이터 제작: ZIP 감사→manifest→마스크/중복/파일 검증→Qwen3-VL-4B-Instruct로 영어 광고 배경 스타일 캡션 생성→검증→near-duplicate group 기준 split. Qwen은 frozen이며 학습하지 않는다.
- 핵심 학습: `openai/clip-vit-base-patch32` 사전학습 CLIP의 **image/vision encoder attention q_proj, v_proj 대상 LoRA**. CLIP text encoder는 frozen. 이미지/스타일 문장을 정규화 임베딩으로 만들어 contrastive 학습. 유사 스타일 이미지가 여러 장일 때 false-negative 문제를 확인하고 필요 시 multi-positive 혹은 ambiguous-negative masking을 별도 옵션으로 구현한다. 비슷한 스타일 검색이 실제 개선되는지는 독립 평가로만 주장한다.
- 검색: 학습 후 gallery 이미지의 임베딩을 다시 계산하고 `embeddings.npy` + `image_ids.json`/metadata로 저장. 텍스트 인코더의 query embedding을 이용해 정규화 내적(=cosine similarity), NumPy Top-5 검색. **Vector DB/서버/FAISS 필수 아님**. 평가 gallery와 시연 gallery를 구분한다.
- 생성: rembg를 이용해 사용자 제품의 알파/마스크를 얻고 캔버스에 배치. 검색된 실제 광고 이미지 파일 1장을 IP-Adapter 참조 이미지로 SD1.5 Inpainting에 전달. 제품 외부 배경 영역을 inpaint한 뒤 원본 제품 픽셀을 재합성. **CLIP 검색 임베딩 자체를 IP-Adapter에 전달하지 않는다.** Qwen·SD1.5·IP-Adapter는 사전학습 체크포인트 그대로 활용하며 SD 자체를 fine-tuning하지 않는다.
- 모델: Qwen/Qwen3-VL-4B-Instruct(접근 가능 여부와 환경 호환성 검증), openai/clip-vit-base-patch32, stable-diffusion-v1-5/stable-diffusion-inpainting, SD1.5 호환 IP-Adapter (`h94/IP-Adapter` 등의 실제 weight와 image_encoder 확인). 임의로 SDXL이나 대형 모델로 변경 금지.
- 기간: 4주. 예산 총 150,000원 이하, GPU 임대 목표 예산 75,000원 이하(나머지 저장 공간/예비비). 로컬 개발 MacBook Pro M1, GPU 작업 Linux/NVIDIA 24GB 1대(예: 3090/A5000). 실제 요금/VRAM/실행 시간은 측정해야 하며 보장 수치로 쓰지 않는다.
- 인력: A 데이터/Qwen, B CLIP/LoRA·검색평가, C IP-Adapter/SD·제품보존, D 통합 UI·실험·검증. 서로 다른 모듈을 병렬 개발 가능하게 한다.
- 목표: 성공적으로 학습하고 실행 가능한 검색 시스템을 MVP로 확보하며, 참조 이미지 조건 광고 생성은 별도 기술 위험으로 취급한다. 생성 품질을 보장한다고 주장하지 않는다.

[가장 중요한 요구: Claude Skills의 역할을 대신하는 실제 Codex Skills 파일]
**반드시** repo-root `.agents/skills/` 안에 네 개의 독립 Skill을 실제로 생성하라.
1. `.agents/skills/bg60k-data-pipeline/SKILL.md` — BG60K ZIP/manifest/mask/Qwen 캡션/샘플 QC/split 작업을 수행할 때 사용.
2. `.agents/skills/clip-lora-retrieval/SKILL.md` — CLIP frozen text + vision LoRA, embedding index, contrastive training 작업 시 사용.
3. `.agents/skills/reference-ad-generation/SKILL.md` — rembg, SD1.5 Inpainting, IP-Adapter, 보호 마스크 및 compositing 작업 시 사용.
4. `.agents/skills/retrieval-evaluation/SKILL.md` — 데이터 누수 점검, 검색 nDCG@5/P@5, 휴먼 라벨, 대조군, 통계·리포트 평가 시 사용.

스킬은 반드시 공식 Codex Agent Skills 형식으로 만들고 **파일명이 정확히 `SKILL.md`**여야 한다. 각 파일 최상단에 YAML frontmatter의 `name`, `description`을 넣고, description에는 **언제 적용하는지와 언제 적용하지 않는지**를 명시하라. 내용에는 입력/출력, 단계별 절차, 재사용 가능한 명령, 구현 시 흔한 오류, 성공 체크, 실패 처리, 참고 파일 경로, 자원 절약 규칙을 포함한다. 단순히 '이 작업을 잘 수행하라'는 추상 지시 5줄로 끝내면 실패다. Skills의 설명은 짧게, 본문은 작업 특화 내용만 적어 전역 프롬프트를 비대하게 만들지 않는다. 가능하면 공식 내장 `$skill-creator`를 사용해 초안을 작성하되, 도구가 없으면 문서 규격을 확인하고 직접 만든다. 생성된 스킬이 실제 발견되는지 확인하고 증거를 남겨라.

[파일별 책임 구분]
- `AGENTS.md`: 저장소 전체에 항상 적용되는 **짧은** 개발 규칙(환경별 실행, 진짜/모의 데이터 구분, 무단 GPU/다운로드 금지, 테스트, Git 안전, 모듈별 API 계약, 실험 재현성, 연구 주장의 근거). 세부 절차를 중복해서 길게 붙이지 말라.
- `GOALS.md`: 사용자 문제, 필수 MVP, 추가 기능, 비목표, 성공 판정 방식.
- `PLANS.md`: 실행 계획. 각 Phase의 목적, 선행 조건, 구현 파일, 최소 테스트, 완료 기준, 실패 시 플랜 B, 재현할 명령. 계획은 프로젝트 변경에 따라 갱신하는 살아있는 문서다. Plan Mode를 지원하는 세션이라면 사용하고, 아니라면 문서 기반으로 계획한다.
- `PROMPTS.md`: 향후 데이터·생성·학습·통합·리뷰 작업을 안전하게 재호출할 수 있는 짧은 입력문. 역할은 현재 이 지시와 중복하지 않도록 참조 위주로.
- `docs/ARCHITECTURE.md`: 학습/추론의 **서로 다른** 데이터 흐름, 인터페이스, 구성 요소별 frozen/trainable 구분, 실패 모드, 순서도를 Mermaid 또는 텍스트로.
- `docs/DATA_CONTRACT.md`: manifest, captions JSONL, splits, evaluation labels, embedding index의 정확한 필드 및 타입, 예시 2~3개, 버전 및 실험 추적 규칙.
- `docs/DECISIONS.md`: 결정을 뒤집을 때 이유와 근거를 기록하는 간단한 ADR/결정 로그.
- `docs/ENVIRONMENTS.md`: Mac M1 CPU/MPS 개발과 Linux CUDA GPU의 차이, 설치·버전 확인 절차(버전은 사전 검증 없이 임의 최신으로 고정하지 말라), 디스크·캐시·모델 라이선스 확인.
- `docs/COST_AND_RISKS.md`: GPU 비용 상한, GPU 시간 로깅, 메모리/다운로드/통합 위험, Go/No-Go.
- `README.md`: 새로 보는 팀원 관점의 목적/사용법/진행 상태/실행 명령. 기존 README가 존재하면 전면 덮어쓰지 말고 충돌 내용을 비교하여 변경하고 근거 기록.
- `.gitignore`: raw dataset, model checkpoints, Hugging Face cache, large embeddings/outputs, local secrets, personal files 등 Git 반영 제외; 예시 작은 fixtures만 추적.

[설계할 코드 트리 — 코드 대신 생성 계획/빈 디렉터리 또는 최소 인터페이스 초안을 만들어도 됨]
repo/
  AGENTS.md GOALS.md PLANS.md PROMPTS.md README.md pyproject.toml .gitignore
  .agents/skills/{bg60k-data-pipeline,clip-lora-retrieval,reference-ad-generation,retrieval-evaluation}/SKILL.md
  docs/{ARCHITECTURE,DATA_CONTRACT,DECISIONS,ENVIRONMENTS,COST_AND_RISKS}.md
  configs/{data,caption,clip_train,retrieval,generation}.yaml
  src/adstyle/{data,caption,clip,search,generation,evaluation,utils}/
  scripts/  tests/fixtures/  data/raw/ data/manifests/ data/captions/ data/splits/ data/eval/
  checkpoints/ indexes/ results/ app.py

[개발 워크플로 — 반드시 구현하라]
1. 저장소 전체·기존 파일을 먼저 읽되 작업과 관련 없는 파일까지 반복 스캔하지 말라. 이미 있는 코드/문서를 최대한 존중한다.
2. 최소 TDD: 핵심 계약 또는 버그에 대한 실패 테스트를 먼저 정의하고, 구현 후 통과시킨다. 현재 단계는 문서 계약 유효성/경로/참조 확인 수준으로 제한한다.
3. 복잡한 기능은 ExecPlan(PLANS.md)에서 진행·완료 기준을 추적한다. 모든 단계에 테스트 명령과 실제 근거를 요구한다.
4. Multi-Agent/Subagent 기능이 가능하면 **서로 다른 파일을 담당하는 독립 작업**(예: 데이터 규격 검토 / 모델 호환성 검토 / 테스트 설계)을 위임할 수 있다. 동일 파일을 동시에 수정시키지 말고, subagent 불가 시 단일 에이전트로 그대로 진행한다. 미지원 기능을 있다고 꾸미지 말라.
5. 승인 없이는 GPU 임대/유료 API 호출/수십 GB 데이터 다운로드/외부 업로드/파괴적 작업/git push 하지 않는다.
6. 문서로만 진행 상태를 '완료'라고 주장하지 않는다. 검증 실행 여부와 blocked 사유를 정확히 기록한다.
7. '학습 성공', '향상', '성능 수치', '실제 생성 결과'를 미실행 상태에서 꾸미지 않는다. Mock은 명시적으로 mock이라고 표시한다.
8. 사용자가 특별히 묻지 않아도 결정 가능한 사소한 사항은 합리적으로 정하되, 데이터 접근 허가/결제/대규모 계산/설계 핵심 변경은 승인 요청 대상으로 둔다.

[이번 턴 종료 조건]
- 위 문서와 Skills가 실제로 존재하고, 링크/상대경로가 맞아야 한다.
- `SKILL.md` 네 개 모두 YAML frontmatter를 읽어 `name`, `description`이 비어 있지 않음을 검증한다.
- 파일 간 중복/모순을 검사한다. `git diff --check` 등 안전한 검사를 실행한다.
- Repo에 있는 원본 자료를 삭제·덮어쓰지 않는다.
- 마지막 출력은 (1) 생성/수정한 파일 목록 (2) 핵심 설계 결론 (3) 실제 실행한 확인 명령과 결과 (4) 미검증 사실/차단 사항 (5) 다음 단계 Prompt 1의 준비물만 간략히 정리하라.
- **이번 턴은 문서·계약·Skill 구축에서 종료하고, 학습이나 대량 다운로드는 시작하지 마라.**
```

---

## PROMPT 1 / 6 — BG60K 데이터 제작 파이프라인: CPU 검증, Qwen 캡션 생성 코드, 분할

```text
이제 우리 CLIP 광고 스타일 검색 프로젝트의 **데이터 파이프라인을 실제로 구현**하라. `AGENTS.md`, `GOALS.md`, `PLANS.md`, `docs/DATA_CONTRACT.md`, `docs/ARCHITECTURE.md`를 이 작업에 필요한 범위만 읽고, Codex Skill `bg60k-data-pipeline`을 사용하라. 이전 파일을 무조건 다시 쓰지 말고 계약을 지켜라.

[범위와 목표]
- 입력: BG60K image ZIP, 선택적 mask ZIP, `bg60k_info.txt` (사용자가 실제 파일을 준비했을 때 사용).
- 출력: 검증된 manifest, 스타일 captions JSONL, 품질 보고서, near-duplicate group 기반 train/val/test JSONL.
- 아직 실물 ZIP이 없다면 **합성 테스트 fixture**를 생성해 CPU 파이프라인을 완성하고, 실물 실행은 명시적으로 BLOCKED 상태로 둔다.
- 12,600장은 이미지 ZIP 0+8의 후보 추정치다. ZIP별 ID 구간을 가정하거나 존재하지 않는 데이터를 만들어 실물 테스트에 사용하지 말라.

[구현할 Python 모듈/CLI]
1. `src/adstyle/data/inspect_archives.py` + `scripts/inspect_bg60k.py`
   - ZIP 중앙 디렉터리의 경로·파일명·중복 ID·PNG 개수·압축 손상(가능할 경우)을 검사.
   - 입력 경로는 CLI 옵션/환경변수/설정으로 받으며 하드코딩 금지.
   - 원본 파일을 수정하지 않고 HTML이 아닌 JSON/CSV+콘솔 요약을 생성.
   - 이미지 ID를 `bg60k/<stem>`으로 namespace 지정하여 BG1K 번호와 충돌 방지.
   - ZIP 0/8이 실제 어떤 번호 영역인지는 검사 결과로만 기록.
2. `src/adstyle/data/build_manifest.py` + `scripts/build_manifest.py`
   - 메타데이터의 실제 포맷을 **샘플 검토한 후** 파서 작성.
   - `dataset_id, image_id, image_path, mask_path?, category?, zip_source, width, height, sha256, phash, duplicate_group_id, status, exclusion_reason` 필드.
   - 손상·0픽셀·극단적 크기 등 실질 문제를 기록. 개인정보/라이선스 이슈 있는 이미지는 제외 가능하게 플래그.
   - `sha256` 동일 이미지 중복 및 pHash near-duplicate 후보 클러스터. pHash만으로 무조건 삭제하지 말라. 그룹 분할과 누수 방지가 목적.
   - ZIP 내부 경로 및 압축 해제 경로 모두 지원할지 계약으로 결정하고 명시. 필요한 경우 ZIP 안전 추출(경로 traversal 방지) 구현.
3. `src/adstyle/data/masks.py` + `scripts/audit_masks.py`
   - 마스크 없는 이미지가 있어도 안전하게 상태 표시.
   - 실제 마스크 극성(제품=흰색/검정색)은 미리 단정하지 않고 이미지+mask 오버레이 30~50개를 저장하여 사람이 확인할 수 있게 한다.
   - 마스크 리사이즈는 nearest neighbor, 합성용 alpha와 이진 학습 마스크 분리.
   - 배경만 보려는 image preprocessing은 **선택적 실험 옵션**으로 두고 full-image를 기본 대조군으로 보존.
4. `src/adstyle/caption/schema.py`, `qwen_captioner.py`, `validate.py`, `scripts/generate_captions.py`
   - frozen `Qwen/Qwen3-VL-4B-Instruct`를 지원하되 설치된 Transformers 모델 API 및 최소 버전의 호환성을 **실제 사용 가능한 문서/버전에 따라 확인**하라. 검증할 수 없으면 실행을 보류하고 명시.
   - 각 이미지에서 foreground 제품 identity나 category를 스타일 캡션의 주 내용으로 쓰지 말고 `palette`, `lighting`, `setting`, `background_material`, `composition`, `mood`, `style_caption_en` 필드를 생성한다.
   - 잘 보이지 않는 특징은 `unknown`; 근거 없는 자세한 스타일 환각 금지. 캡션은 영어로, 스타일 질의도 우선 영어 기준. 한국어 입력은 별도 번역 경로/품질 검증 전까지 동일 성능을 약속하지 말라.
   - JSON 스키마 및 타입 검증, 배치 실패와 재시도, 오류 log, `image_id` 키로 중복 처리 방지, **resume / skip-existing / incremental append**를 구현.
   - `model_id`, `model_revision`, `caption_prompt_version`, `timestamp`, `schema_version`, `status`, `error_reason` 등의 provenance 기록.
   - `--dry-run`이나 `--mock-captioner` (CPU) 지원. Mock이 real output과 뒤섞이지 않도록 레코드 필드에 표기하고 train에 기본 제외.
   - 샘플 50~100장 파일럿 모드, 사람 QC 200~300장 검수 샘플 및 보고서. **대량 12K 자동 생성은 허가 받기 전 실행 금지.**
5. `src/adstyle/data/split.py` + `scripts/make_splits.py`
   - SHA/pHash/광고 시리즈 유사도 그룹 단위 train/val/test (예: 80/10/10, 실제 그룹 크기 영향 설명).
   - 같은 duplicate_group_id가 split을 가로지르지 않도록 검증. 정렬, seed, stratification 가능 여부, 범주 분포 기록.
   - 학습 이미지/caption 쌍은 schema-valid + real-caption + 파일 존재 조건을 만족해야 함.
   - CLIPScore를 자동 정답 검사/데이터 삭제 기준으로 사용하는 것은 금지(평가의 순환성).

[테스트 우선 / 검증]
- `pytest` 기반 합성 이미지/마스크/가짜 ZIP/메타데이터 fixture 생성. 모델 다운로드나 CUDA 없이 CPU에서 통과해야 한다.
- 누락 메타데이터, PNG 비이미지, 손상 ZIP, 동일 ID 다른 경로, ZIP 경로 traversal, 마스크 반전, 흑백 모드, 이미지 크기 불일치, 재시작 중복 생성, 중복 그룹 누수, malformed JSON, 빈 캡션을 검사.
- 정상 fixture 30~50장으로 `inspect -> manifest -> mock caption -> validate -> grouped split` 명령을 실제 실행해 결과 파일과 row-count/log 출력. 테스트 과정에서도 mock은 mock으로 식별돼야 한다.
- 소규모 사람 검수 결과를 CSV로 기록하는 annotation template도 생성(이미지 ID, 판단, 오류 유형, 메모).
- `pyproject.toml` 또는 lock/constraints에 버전 호환성을 고정하되, Mac M1과 CUDA 의존성이 다른 점을 문서화. 프로젝트 전체를 불필요하게 최신 버전으로 업데이트하지 않는다.
- 데이터/모델 사용 라이선스와 다운로드 위치를 확인하고 실제 데이터 재배포 기능을 만들지 말라.

[완료 정의]
- 실물 데이터 부재 시 'CPU/mock 테스트 통과, 실제 BG60K/Qwen 처리 미검증'이라고 정확히 출력.
- Python CLI 예시 5개, 생성 파일 예시 2개, 실측된 처리시간/메모리(측정했을 때만) 제공.
- `PLANS.md`와 진행 로그에 완료/차단 사항을 갱신.
- `git diff --check`, 관련 pytest 등 실제 실행 결과 기재.
- GPU 호출·대형 다운로드·유료 실행은 아직 금지. 다음 Phase를 자동 시작하지 말 것.
```

---

## PROMPT 2 / 6 — 생성 파이프라인 기술 가능성 검증 (학습 전 조기 Go/No-Go)

이 단계를 CLIP 학습보다 **일찍** 수행하는 이유는 SD1.5 Inpainting+IP-Adapter 결합 자체가 가장 큰 기술 리스크이기 때문이다. 데이터 전체 캡션을 생성하기 전에 통합 가능 여부를 확인한다.

```text
이번 턴은 광고 생성 모듈의 조기 기술검증에 집중하라. CLIP 학습이나 전체 데이터 캡셔닝을 실행하지 마라.

`AGENTS.md`, `PLANS.md`, `docs/ARCHITECTURE.md`, `docs/COST_AND_RISKS.md`를 필요한 범위만 참고하고 Codex Skill `reference-ad-generation`을 적용하라. 목표는 `rembg → 캔버스/마스크 → SD1.5 inpainting → (가능하면) SD1.5 호환 IP-Adapter → 원본 제품 픽셀 합성`의 **실제 사용 가능한 최소 파이프라인**이다.

[구현]
- `src/adstyle/generation/masks.py`: 사용자 입력 이미지로부터 제품 alpha와 이진 foreground mask를 얻고, 이를 SD inpainting mask로 변환하는 모듈. Diffusers 기본 규칙 '흰색 mask=재생성, 검정색 mask=유지'를 버전별로 검증하고 테스트로 고정. rembg 실패 시 명시적 오류 또는 사용자가 올린 마스크 사용.
- `src/adstyle/generation/composite.py`: 512x512 캔버스에 제품을 비율 유지하여 배치하고 배경만 새로 생성하도록 준비, 마지막에 **원본 제품 픽셀(변형 최소화)**을 alpha composite. 외곽 feathering, 제품 그림자와 배경 접촉, crop/out-of-bounds 처리.
- `src/adstyle/generation/sd_inpaint.py`: `stable-diffusion-v1-5/stable-diffusion-inpainting` 경로를 기본값으로 쓰는 Diffusers pipeline 래퍼. prompt, negative_prompt, seed, width/height, steps, guidance, dtype/device, output metadata.
- `src/adstyle/generation/ip_adapter.py`: **실제 사용하는 SD1.5/파이프라인에 호환되는 IP-Adapter checkpoint와 image_encoder**를 문서 확인 후 로드하고, `ip_adapter_image`에 검색된 **원본 참조 이미지 파일**을 전달. CLIP 검색 벡터를 넣는 코드를 작성하면 실패로 본다. `ip_adapter_scale`을 노출한다.
- `src/adstyle/generation/pipeline.py`: text-only / reference-conditioned 비교를 동일 입력으로 실행할 API. 모델을 매 호출마다 로딩하지 않도록 lazy load/cache. GPU 단계와 CPU 이미지 가공을 분리.
- `scripts/generation_smoke.py`: 합성 테스트 이미지 + 예시 허가된 제품 이미지 1장으로 각각 CPU geometry tests, 실제 모델 smoke (GPU 승인 시)를 실행.
- `docs/GENERATION_COMPATIBILITY.md`: Diffusers/Transformers/Torch 버전, SD 체크포인트, IP-Adapter weight, image encoder, mask 규칙, dtype/device, VRAM, 실제 확인한 호환 여부와 구체적인 장애.

[비교 실험]
A. text-only SD1.5 inpaint (IP-Adapter 없음).
B. 선택 참조 이미지 1장 + SD1.5 IP-Adapter inpaint.
C. 선택적으로 BG60K product mask로 reference의 제품 영역을 가려 content leakage 감소 시도(기본 필수 아님).
기본 실험은 동일 제품·seed·프롬프트·steps 등 생성 조건을 통제한다. 스타일과 함께 원치 않는 reference 제품이 복사되는지 기록한다.

[하드 제약]
- Mac M1은 이미지 처리와 CPU geometry test가 기본. NVIDIA 24GB GPU에서 실모델 테스트.
- GPU 확보/유료 테스트는 내가 허가하기 전에는 수행하지 말고 `--dry-run`과 검사 코드까지만 실행해라.
- 공식 문서에 없거나 API 시그니처가 바뀌었으면 무작정 오래된 예제 코드를 복사하지 말고 설치 버전에서 검증하라.
- IP-Adapter 결합이 실제로 실패하면 '성공'으로 기록하지 말고 오류/VRAM/충돌 버전을 남긴다. fallback은 text-only를 명시적으로 사용하는 기능 플래그이지 숨겨진 성공 대체물이 아니다.
- SD 모델과 IP-Adapter 모델을 학습시키지 말라. 대형 모델/가중치 다운로드는 승인 필요.

[테스트]
- mock diffusion backend로 입력·mask·seed·결과 크기·파일 저장·composite 코드 전체 테스트.
- mask inversion, 제품 복원 픽셀 차이, RGBA/EXIF orientation, transparent border, fallback flag, mismatched dimensions를 pytest로 검증.
- 가능하다면 `scripts/generation_smoke.py --dry-run`을 실제 실행하고 리포트를 남겨라.
- GPU 사용 승인된 상태에서만 real model smoke 1개 실행. 실행 시간과 peak VRAM 기록. 성공했을 때에만 Go 판정.

[완료 조건]
- `text-only`, `IP-Adapter+inpaint`, `original-product compositing`이 서로 분리된 인터페이스를 갖는다.
- 기술검증 결과를 GO / NO-GO / NOT_TESTED 셋 중 하나로 정확하게 기록한다.
- 실패 시 다음 구현에서 검증된 text-only 생성으로 낮추는 명확한 선택지를 남긴다.
- 끝나면 더 큰 GPU 작업을 자동 진행하지 않는다.
```

---

## PROMPT 3 / 6 — CLIP LoRA 학습·임베딩 검색·독립 검색 평가 전체 구현

```text
Codex Skill `clip-lora-retrieval` 및 `retrieval-evaluation`을 사용하여 **CLIP fine-tuning·검색·평가** 파이프라인을 실제로 구현하라. `AGENTS.md`, `docs/DATA_CONTRACT.md`, `PLANS.md`의 기존 계약을 준수한다. 무엇보다 먼저 CPU/mocked data로 재현 가능한 테스트를 구축하고, NVIDIA GPU에서 실행할 학습 스크립트를 만들어라. **학습이 실제로 실행되지 않았다면 성공/성능 개선을 주장하지 마라.**

[필수 아키텍처]
- Base model: `openai/clip-vit-base-patch32` (CLIP Image Encoder + CLIP Text Encoder).
- CLIP text encoder: frozen. 학습 중 gradient와 파라미터 업데이트가 없는지 테스트.
- CLIP vision encoder: attention `q_proj`/`v_proj` 존재 여부와 정확한 내부 모듈명을 모델 객체에서 먼저 탐색; 존재하는 target에 PEFT LoRA 적용. `print_trainable_parameters`, gradient inspection, 실제 trainable 이름과 개수 기록. 어떤 경우에도 모델 이름을 미검증한 문자열을 추측해 LoRA를 적용하지 마라.
- Pair: (advertisement image, Qwen-generated background-only English style caption).
- Image/Text projected embeddings: 동일 CLIP 공간, L2-normalize한 512D(해당 체크포인트에서 실측 확인). Text tokenizer 77 token 제한을 처리(잘림 여부 로깅/캡션 길이 체크).
- Loss: 우선 image↔text 대칭 InfoNCE/CLIP loss를 정확히 구현하되 **하나의 스타일 설명이 여러 이미지와 일치할 때 in-batch false negatives가 문제**임을 코드/문서로 표현. near-duplicate group, 동일/거의 동일한 캡션, 동일 스타일을 갖는 이미지에 대해 마스킹 또는 multi-positive contrastive loss를 별도 옵션으로 구현·테스트. multi-positive 라벨을 근거 없이 자동 진실로 취급하지 마라.
- CPU smoke: 이미지 12~24장 fixture, trainable LoRA가 1 optimizer step 후 바뀌는지, frozen text가 그대로인지, gradient 유한한지, loss가 계산되는지. 수치 개선을 요구하지 말라.
- Pilot 학습: 실제 valid train 데이터가 준비되고 GPU 승인된 경우에만 1.5K~3K 대상으로 소규모 실험. batch/gradient accumulation/precision/seed/early stop/checkpoint/resume 가능하게 구성. 한 번의 파일럿으로 12K 전체 학습을 자동 시작하지 않는다.

[생성할 구현과 CLI]
- `src/adstyle/clip/dataset.py` — manifest+caption+split을 조인하는 PyTorch Dataset/DataLoader, 이미지 전처리, malformed data handling.
- `src/adstyle/clip/model.py` — base CLIP loading, freezing, LoRA injection, trainable parameter audit, load/save adapters.
- `src/adstyle/clip/losses.py` — 정확한 대칭 CLIP loss, false-negative masking 및 선택적 multi-positive objective, shape/unit tests.
- `src/adstyle/clip/trainer.py` 와 `scripts/train_clip_lora.py` — train loop, val monitoring, device CUDA/MPS/CPU의 지원 범위 명시, bf16/fp16 안전성, gradient scaler 필요 여부, checkpoint, resume, seed, structured logging, OOM 친화적 설정.
- `src/adstyle/search/embed_gallery.py` 와 `scripts/build_gallery.py` — 학습한 adapter를 실제 vision encoder에 로드한 뒤 **gallery 전체를 새로 임베딩**, L2 normalization, float32 `.npy`, `index_meta.json` (base model revision, adapter hash, preprocessing, image_id mapping, embedding dim, gallery split) 기록.
- `src/adstyle/search/retrieve.py` 와 `scripts/search_styles.py` — frozen CLIP text encoder로 query를 인코딩, 같은 모델 패밀리/processor, NumPy dot-product Top-k, tie-breaking deterministic, score+image_id+image_path 반환. **별도의 Vector DB 구축 금지**. query가 너무 길거나 이미지 경로가 없는 경우 명시적 오류.
- `src/adstyle/evaluation/retrieval.py` 와 `scripts/evaluate_retrieval.py` — Top-5, P@5, nDCG@5; bootstrap CI는 가능할 때만. baseline/fine-tuned 결과 동일 gallery/query 조건 평가.
- `scripts/make_eval_pool.py` — 사람 평가용 40~60개 스타일 질의 템플릿 및 base/LoRA pooled retrieval 후보 CSV. Query는 평가자가 **직접** 작성하고 relevance grade 0/1/2로 평가. pseudo-caption이나 같은 CLIP 모델 점수를 검색 정답이라고 사용하지 말라. Unjudged 결과/풀의 불완전성을 메트릭 리포트에 명시.
- config 파일, seed/logs, `results/retrieval_metrics.json` 예시 schema, README 실행 명령.

[평가의 엄격한 분리]
- train/val/test는 near-duplicate group 누수가 없어야 한다.
- Fine-tuning 성능 평가용 gallery는 학습 이미지와 분리된 held-out subset을 기본으로 한다. 사용자가 보는 데모 gallery는 그 이후 별도 생성할 수 있다.
- 사람이 정의한 스타일 텍스트로 base CLIP vs LoRA CLIP 검색을 공정히 비교한다. 인간 relevance labels가 없으면 P@5/nDCG@5 '측정 완료'라고 주장하지 않는다.
- style-only retrieval이 category/제품 identity 편향을 재현할 위험이 있으므로, 일부 질의를 제품 종류가 다른 이미지에도 적용하는 category-cross retrieval 샘플 평가를 포함.
- 제품 분류 유사도 증가를 '광고 스타일 검색 성공'으로 잘못 발표하지 않는다.
- 모든 비교에서 gallery 구성, query, tokenizer, retrieval sorting, preprocess 동일하게 맞춘다.

[테스트]
1. text encoder와 CLIP base weights 동결(허용된 LoRA 제외).
2. LoRA target 발견 실패 시 silent no-op 없이 명시적 실패.
3. Contrastive logits shape, positive labels, multi-positive edge cases, repeated caption, empty batch, no NaN.
4. `image_embedding`과 `query_embedding` 차원 일치 및 L2 norm.
5. `.npy` row와 metadata image_ids의 순서 일치, 잘못된 checkpoint/index 버전 감지.
6. handcrafted toy 4-vector 예제로 코사인 Top-k ranking의 수치 검증.
7. handcrafted relevance grades로 P@5/nDCG@5를 손계산 기대값과 비교.
8. group split leakage 및 duplicate queries/ratings 검증.
9. CPU smoke suite를 GPU·실데이터 없이 실제 실행.

[산출물과 종료]
- CPU에서 실행 가능한 synthetic end-to-end `small fixture -> single training step -> index -> retrieval -> toy evaluation`을 테스트한다.
- Real train/metrics는 사용자 승인/실제 데이터/사람 라벨/GPU가 있을 때만 수행.
- optimizer 설정, 파라미터 수, checkpoint 경로, 예상 메모리 위험과 실측값(실행한 경우)을 문서화.
- `PLANS.md`/의사결정 로그 갱신 후 이번 단계에서 종료.
```

---

## PROMPT 4 / 6 — 데이터·CLIP·광고 생성 모듈 통합 + Gradio 로컬 데모

```text
이제 기존 세 파이프라인을 **로컬 시연 가능한 하나의 사용자 워크플로**로 연결하라. 이번 단계는 통합 및 UI 작업이며 학습 파이프라인을 임의로 재설계하거나 학습을 다시 돌리는 단계가 아니다. `AGENTS.md`, `PLANS.md`, `docs/ARCHITECTURE.md`, `docs/DATA_CONTRACT.md`의 실제 구현 상태를 조사하고 필요한 skill을 적절히 호출하라.

[사용자 스토리]
사용자가 Gradio 앱을 열어 (1) 단일 제품 사진(파일 업로드), (2) 스타일 문장(영어 기준; 한국어는 번역/지원 범위가 확인됐을 때만 지원)을 입력한다. 시스템은 학습된 CLIP으로 BG60K gallery 검색 Top-5 광고 이미지와 유사도 점수를 보여 준다. 사용자는 검색 결과 1장을 선택하거나 기본 Top-1을 사용한다. rembg로 제품을 분리하고 SD1.5 Inpainting + IP-Adapter에 선택된 **실제 레퍼런스 사진**을 전달해 배경을 생성한다. 마지막에 원본 제품을 합성해 결과와 원본/마스크/선택 레퍼런스를 비교 표시한다.

[명시적 인터페이스]
- `retrieve_styles(style_query: str, top_k: int, index_path: Path, model_paths: ...) -> list[SearchResult]`
- `prepare_product(product_image: PIL.Image, canvas_config: ...) -> ProductCanvas` (RGB canvas, RGBA foreground, keep/generated masks, placement)
- `generate_ad(product_canvas: ProductCanvas, reference_image: PIL.Image | None, style_query: str, generation_options: ...) -> GenerationResult` (result image, metadata, status)
- `app.py`: Gradio UI. 내부에서는 서비스 함수 호출만 하며 학습 코드에 직접 의존하지 않음.
- 위 타입/함수명을 구현 상태에 맞게 약간 조정할 수 있으나, 변경하면 문서와 테스트 모두 갱신.

[필수 UI]
- 제품 사진 업로드, 스타일 텍스트 입력, Top-5 이미지 썸네일과 점수, 1장 선택, 생성 옵션(steps/seed/adapter_scale/제품 크기/위치 최소 범위).
- 검색만 실행 버튼과 생성 실행 버튼 **분리**. 사용자가 매 검색마다 SD를 돌리지 않게 한다.
- 생성 옵션: text-only baseline과 reference-conditioned 선택 (실제 조건부 경로가 성공적으로 확인됐을 때만 활성화).
- 원본/레퍼런스/추출 제품/생성 결과 미리보기, 결과 이미지 저장, 메타데이터 JSON 저장.
- 모델·인덱스·이미지 파일이 없으면 사용자에게 '설치/데이터 미준비'를 명시하고 크래시 대신 안내. 다만 **가짜 AI 결과 이미지를 성공 결과처럼 보여주면 안 됨**. 개발 mock은 명백하게 MOCK 배지/텍스트로 구분.
- 모델 지연 로딩, 검색 모델과 SD 모델 메모리 수명 관리, 파일 경로 안정성, 입력 이미지 크기 제한과 악성 경로 취급 회피.
- 로컬 Mac에서 CPU/mock 기반 UI를 시연할 수 있고, GPU가 연결된 환경에서 실생성 경로를 선택할 수 있어야 한다.

[생성 품질/보존]
- 검색된 이미지의 제품 내용이 최종 결과로 누출될 수 있다는 것을 기본 리스크로 표시.
- Stable Diffusion 결과에 사용자 제품 픽셀이 덮어씌워지지 않도록 masked background + original foreground alpha composite 적용.
- 원본 제품 외형을 보존하는 것과 현실적인 접촉 그림자/조명 일치가 별개라는 점을 README에 명시.
- GPU 메모리 부족/adapter 버전 충돌 발생 시 text-only fallback은 사용자 UI에서 표시해야 하며 평가에서는 다른 실험군으로 기록.

[통합 테스트]
- mock components로 Upload -> Search Top-5 -> Select -> Generate -> Composite -> Save 시나리오를 실제 실행.
- 실모델 테스트는 승인받은 GPU/모델 가중치가 준비된 경우에만 수행.
- Top-5가 gallery에 실제로 존재하는 파일을 가리키는지 확인. CLIP index/adapter revision mismatch를 감지.
- 마스크 product preservation 픽셀 검증, seed와 설정 재현성, 에러 메시지, 빈 질의, RGB/RGBA, 이미지 비율 테스트.
- `scripts/demo_smoke.py` 및 README에 실행 명령 제공.
- 네 담당자가 별도 브랜치/모듈에서 작업한 코드를 정리하는 상황을 가정해 public API와 config 경계를 명확히 해 달라.

[결과 보고]
실제 실행한 smoke 테스트/스냅샷 경로, 통합에 필요한 데이터·모델 목록, 현재 기능별 REAL/CPU_MOCK/BLOCKED 상태를 명시. 채팅 설명만으로 끝내지 말고 앱 코드·테스트·문서 실제 수정 후 종료하라.
```

---

## PROMPT 5 / 6 — 최종 독립 검증, 공정한 실험, 재현성 및 발표용 증거 정리

```text
이 프로젝트를 4주 미니프로젝트 제출/시연 관점에서 **독립적인 코드 리뷰와 재현성 검증**으로 마무리하라. 지금까지 만든 기존 코드를 전제로 결함·데이터 누수·허위 완료 표시·모델 연결 오류를 먼저 찾고 심각도 순으로 수정하라.

[행동]
- `AGENTS.md`, `GOALS.md`, `PLANS.md`, 실제 코드와 테스트, 각 Skill의 해당 지침을 필요한 만큼 읽는다.
- Multi-Agent/subagents가 지원되면 읽기 중심의 3개 독립 검토를 맡긴다: A 데이터 누수/캡션 신뢰성, B CLIP frozen/LoRA/검색 평가, C SD/IP-Adapter/mask/원본 제품 보존. 동일 파일 동시 수정을 금지하고 최종 메인 에이전트가 리뷰를 병합하고 우선순위대로 수정한다. 미지원이면 단일 에이전트가 순차 검토.
- 실제 문제가 없는 것은 문제라고 만들지 말고, 테스트를 실행하지 않았으면 PASS라고 쓰지 말라.

[필수 평가 설계]
Retrieval:
- Base CLIP와 LoRA CLIP을 **동일한 held-out gallery와 동일한 human-authored queries**로 평가.
- P@5, nDCG@5 및 제품 카테고리 편향 사례 보고. 미평가 문서·부족한 relevance pool은 명시적으로 limitation으로 표기.
- Python/NumPy float32 normalized embeddings, index/checkpoint version integrity, duplicate-group split leak 재확인.
Generation:
- G0: no retrieval, text-only SD1.5 Inpainting.
- G1: Base CLIP retrieval + 선택된 광고 이미지 + IP-Adapter Inpainting.
- G2: LoRA CLIP retrieval + 선택된 광고 이미지 + IP-Adapter Inpainting.
- reference route 실패 시 G1/G2를 '실험 성공'으로 둔갑시키지 말고 수행 불가 표시.
- 동일한 제품 사진/스타일 문장/seed/해상도/추론 steps/기타 하이퍼파라미터 통제.
- 여력이 될 경우 10~15개 제품 × 2개 스타일 요청 × 3 조건 (~60~90개 결과물 후보). 실제 인력/VRAM/비용에 맞춰 축소 가능. 3~5명의 블라인드 평가로 스타일 일치/제품 보존/자연스러움의 등급 평가. 실험 결과 측정 전까지 어떤 개선 수치도 작성하지 않는다.

[재현성 검증]
- 기본 `pytest` 통과, `ruff` 또는 설정한 linter, import/package build, `git diff --check`.
- `scripts/smoke_data.py` 또는 실제 동등 명령, `scripts/smoke_clip.py`, `scripts/demo_smoke.py`의 CPU 검증을 실제로 수행.
- CUDA/model 실험은 예산 사용 사전 승인 후에만 실행하며 비용과 시간 기록.
- `requirements`/`pyproject` 환경과 모델 ID/revision, adapter SHA, seed, config, data split manifest ID, image metadata를 결과마다 기록.
- 동료가 컴퓨터를 바꿔도 재현할 수 있게 `README.md`에 Python 설치, Mac M1 로컬 테스트, CUDA 실행, BG60K 파일 배치 경로, Qwen 캡션 실행, LoRA 학습, gallery index 생성, 검색 평가, Gradio 실행을 명령 단위로 구분.
- 기여 저작권/데이터 이용허가/개인 이미지 취급·Git 제외·상업적 사용 미확인 한계를 기록.

[완료 산출물]
1. `results/final_verification.md`: 요구사항별 PASS / FAIL / NOT_RUN / BLOCKED, 명령, 실제 output 경로, 근거.
2. `results/experiments/`: 실행한 실험의 config + metrics CSV/JSON + 예시 그림. 실행하지 않은 실험은 실행 계획과 별도 저장.
3. `results/failure_cases.md`: 오류 유형·원인·개선책·대표 사례(근거가 있을 때만).
4. `docs/TEAM_HANDOFF.md`: 네 담당자의 모듈/작업, 4주 일정 대비 실제 상태, 우선순위별 다음 작업.
5. `README.md`: 처음 보는 팀원도 '무엇을 입력하고 무엇이 나오며 어떤 모델을 우리가 실제 학습했는지' 1분 이내 이해 가능하게 최신화.
6. `PLANS.md`: 각 phase 최종 상태(완료·차단·보류)와 증거 정리.

[엄격한 완료 기준]
- 코드를 구현했고 CPU 테스트가 통과해도 **GPU 학습 자체를 하지 않았다면** '실제 Fine-tuning 완료'가 아니다.
- 사용자가 평가 라벨을 만들지 않았는데 모델이 스타일 검색에서 개선됐다고 주장하지 말라.
- 같은 모델이 만든 Qwen 캡션 및 CLIP cosine 점수를 human evaluation 정답으로 대체하지 말라.
- 생성된 배경의 스타일 적합도 향상과 제품 픽셀 보존을 독립적으로 평가하라.
- 하나라도 데이터/가중치/예산 조건 때문에 불가능하면 어떤 명령까지 실행했는지와 필요한 준비물을 정확히 보고하라. 성공처럼 보이는 mock 파일을 실제 제출 결과로 포장하지 마라.
- 프로젝트 전체를 자동으로 리팩터링하거나 다른 모델로 교체하지 말라. 중요한 변경은 리스크와 대안을 비교한 후 승인받아라.
```

---

## 모든 프롬프트를 적용할 때 공통 운용 규칙

1. **같은 Codex 저장소에서** Prompt 0 → 1 → 2 → 3 → 4 → 5 순으로 보낸다. 각 단계는 이전 단계 파일을 읽고 실행하도록 작성되어 있으므로 **각각 새 저장소에서 보내면 안 된다**.
2. Prompt 0에 들어가기 전에 기존 프로젝트용 `README.md`, `bg60k_info.txt`가 있으면 저장소 안에 배치한다. 대용량 데이터 ZIP이 없어도 Prompt 0, 1의 CPU 테스트, Prompt 2의 dry-run, Prompt 3의 toy-training, Prompt 4의 mock 통합은 가능하다.
3. 실제 GPU가 필요한 **Qwen 대량 캡션, CLIP 학습, 실제 Stable Diffusion 추론**은 별도의 사용자 승인과 인스턴스 설정 이후 실행한다. 코드를 만든 것과 실험한 것을 구분한다.
4. Codex CLI에서 프로젝트 Skill은 이름 또는 `/skills`·`$skill-name`으로 호출할 수 있다. Skills가 잘 등록됐는지 확인하고 이름 충돌이 있는지 점검한다.
5. **Multi-Agent는 사용 가능한 환경에서만** 사용한다. 리뷰와 독립 모듈 구현에 유리하지만, 동일 파일 수정이나 한 GPU에 동시 대형 모델을 띄우는 데는 불리하다.
6. 새롭고 큰 요구가 생기면 `GOALS.md`→`PLANS.md`→`docs/DECISIONS.md`를 갱신하고 해당 Phase만 다시 구현한다. 각 터미널 명령을 모든 매번 프롬프트에 중복해 붙이지 않는다.
7. 진짜 합성 모델 실행이 어렵다면 **검색 프로젝트라도 독립적으로 완성**한다. 대신 생성 파이프라인의 미완성을 숨기지 않는다.

## Codex 공식 문서 및 모델 참고

- Codex Skills: https://developers.openai.com/codex/skills
- Codex AGENTS.md: https://developers.openai.com/codex/guides/agents-md
- Codex Subagents: https://developers.openai.com/codex/multi-agent
- ExecPlans: https://developers.openai.com/cookbook/articles/codex_exec_plans
- Iterating Development Workflows with Codex (2026): https://developers.openai.com/cookbook/examples/codex/iterating-development-workflows-with-codex
- BG60K: https://github.com/Whileherham/BG60k
- CLIP: https://huggingface.co/openai/clip-vit-base-patch32
- Qwen3-VL 모델: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
- SD1.5 Inpainting: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting
- IP-Adapter: https://huggingface.co/docs/diffusers/en/using-diffusers/ip_adapter
