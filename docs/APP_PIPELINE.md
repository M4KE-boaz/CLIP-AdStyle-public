# 앱 파이프라인 — 웹 프론트엔드 구현용 명세

> 현재 Gradio 앱(`app.py`)이 하는 일을 화면·입력·출력·선택지 단위로 정리했다. 새 웹은 이 흐름과 제약을 그대로 따르면 된다. 백엔드 로직은 모두 `src/adstyle/demo/service.py`의 `DemoService`에 있고, `app.py`는 화면 연결만 한다.

## 1. 전체 흐름

```
[1 제품 업로드] ──► 원본 미리보기
        │
[2 스타일 문장] ─(한글이면 번역)─► CLIP+LoRA 텍스트 임베딩 ─► test gallery 1,266장과 cosine ─► Top-5
        │                                                                     │
        │                                                   [3 참조 1장 선택] ◄┘ (기본 Top-1)
        ▼
[4 생성 옵션 + Generate]
   제품 배경 제거(rembg 또는 사용자 마스크) → 512×512 캔버스에 배치 → 보존/재생성 마스크
   → SD1.5 inpainting (text-only: 문장만 / reference: 문장 + 선택한 참조 사진을 IP-Adapter로)
   → 생성된 배경 위에 원본 제품 픽셀을 다시 합성 (제품 내부 픽셀 차이 0 검사)
        ▼
[5 결과] 결과 PNG, 메타데이터 JSON, 중간 이미지들
```

검색과 생성은 **별도 버튼**이다. 검색은 생성 모델을 부르지 않는다. 생성은 검색 없이도(text-only) 가능하지만, reference 모드는 같은 문장으로 검색한 결과에서 참조를 골라야 한다.

## 2. 단계별 입력 · 표시 · 선택

### 단계 0. 준비 상태 (페이지 로드 시)

`DemoService.readiness()` → 기능별 상태. 웹은 이 값으로 버튼 활성/비활성을 정한다.

| 키 | 값 | 화면 처리 |
|---|---|---|
| `search` | `READY_NOT_RUN` / `BLOCKED` / `CPU_MOCK` | BLOCKED면 검색 버튼 비활성 + `message` 표시 |
| `text_only` | 위와 같음 | BLOCKED면 **Generate 버튼 비활성** (GPU 없는 환경은 항상 BLOCKED) |
| `reference` | 위와 같음 | BLOCKED면 생성 방식에서 "Reference" 선택지 숨김 + 사유 표시 |
| `segmentation` | `READY_NOT_RUN` / `BLOCKED` | BLOCKED면 "일반 사진은 마스크나 투명 PNG가 필요" 안내 |

각 항목은 `{"status": ..., "message": ...}` 형태다. `CPU_MOCK`이면 "진단용, AI 생성 결과 아님" 배지를 크게 보여야 한다.

### 단계 1. 제품 사진 업로드

| 구분 | 내용 |
|---|---|
| 입력 | 이미지 파일 1장: PNG / JPEG / WebP, 20MB 이하, 20메가픽셀 이하, 애니메이션 불가 |
| 선택 입력 | 제품 마스크 PNG (원본과 같은 크기, **흰색=제품**, 검정=배경). rembg가 잘못 자를 때 사용 |
| 표시 | 원본 미리보기 (EXIF 회전 보정된 RGBA) |
| 오류 문구 예 | "단일 PNG/JPEG/WebP 이미지가 필요합니다", "20 MB 제한을 초과했습니다" |

배경 분리 우선순위: 사용자 마스크 → 이미 투명 배경(alpha)인 PNG → rembg 자동. 셋 다 없으면 오류(임의로 사각형을 자르지 않음).

### 단계 1-b. 검색 모델 버전 선택 (설정에 버전이 2개 이상일 때만)

| 구분 | 내용 |
|---|---|
| 입력 | 드롭다운 1개. 선택지는 `DemoService.versions()` → `[(label, name), ...]`. 기본값은 설정의 첫 번째 버전 |
| 처리 | `DemoService.set_version(name)`. 해당 버전의 adapter와 index로 바꾸고, 올라가 있던 검색 모델을 내린다(다음 검색 때 새로 로드, CPU 약 2초) |
| 상태 초기화 | 버전을 바꾸면 기존 검색 결과·선택·생성 결과를 모두 비우고 "다시 검색하세요"를 표시 |
| 안전장치 | 다른 버전에서 만든 `SearchSession`으로 선택·생성하면 "검색 모델 버전이 바뀌었습니다" 오류 |
| 표시 | 검색 완료 상태 문구에 `모델: <label>` |

모든 버전의 검색 대상은 **같은 test 1,266장**이다. 그래서 같은 문장을 버전만 바꿔 넣으면 학습량에 따른 차이를 직접 비교할 수 있다. 버전 목록은 서버 설정 `search_versions`에서만 정하고, 사용자가 경로를 넘기지 않는다. adapter 없는 원본 CLIP은 설정에 `"baseline": true`로 명시한 경우에만 허용된다.

### 단계 2. 스타일 문장 → 검색

| 구분 | 내용 |
|---|---|
| 입력 | 텍스트 1개. 영어 권장. 번역 설정 시 한국어 가능 |
| 제약 | 빈 문자열 불가, 1000자 이하, CLIP 토큰 77개 이하(초과 시 오류). 번역 설정이 없으면 한글 포함 시 거절 |
| 처리 | 한글 → 로컬 Qwen 번역 → 영어 문장으로 검색. 같은 문장은 번역 캐시 |
| 표시 | Top-5 이미지(썸네일), 각 `#순위 · 점수`. 번역된 경우 `번역: 원문 → 영어` |
| 점수 의미 | cosine similarity. **확률이나 품질 점수가 아님** (보통 0.2~0.35) |
| 상태 초기화 | 문장을 수정하면 기존 검색 결과·선택·생성 결과를 모두 비운다 |

`DemoService.search(query)` → `SearchSession`:

| 필드 | 의미 |
|---|---|
| `query` | 실제로 검색에 쓴 영어 문장 |
| `source_query` | 한국어 원문 (번역 안 했으면 `null`) |
| `hits[]` | 5개, 각 `image_id`, `image_path`, `score`, `rank` |
| `reference_hashes[]` | 각 결과 파일 SHA-256 (선택 시 위변조 검사용) |
| `index_sha256` | 검색 인덱스 버전 |
| `status` | `REAL` / `CPU_MOCK` |
| `version` | 검색에 쓴 모델 버전 `name` (버전 설정이 없으면 `null`) |

### 단계 3. 참조 선택

| 구분 | 내용 |
|---|---|
| 선택지 | Top-5 중 1개 (드롭다운, 기본 Top-1). 라벨 예: `Top 1 · 0.3011 · 14554` |
| 표시 | 선택한 참조 원본 확대(최대 512×512) |
| 규칙 | 선택은 **순번(0~4)**으로만 서버에 보낸다. 클라이언트가 파일 경로를 보내지 않는다 |

`DemoService.select(session, i)` / `reference_preview(session, i)`. 인덱스가 바뀌었거나 파일이 변하면 "다시 검색하세요" 오류.

### 단계 4. 생성 옵션 + Generate

| 컨트롤 | 타입 | 범위 / 기본값 | 설명 |
|---|---|---|---|
| 생성 방식 | 라디오 | `text_only`(기본) / `reference` | reference는 준비 상태가 READY일 때만 노출 |
| 참조 실패 시 text-only 재시도 | 체크박스 | 기본 꺼짐 | 켜면 실패 시 text-only로 재생성하고 `fallback_text_only` 실험군으로 기록 |
| Steps | 슬라이더 | 1~50 (서비스 허용 1~100), 기본 20 | 디퓨전 단계 수 |
| Seed | 정수 | 기본 42, 0 이상 | 같은 seed·옵션이면 같은 결과 (MOCK에서 바이트 동일 검증, 실제 GPU는 미검증) |
| IP-Adapter scale | 슬라이더 | 0~1, step 0.05, 기본 0.6 | 참조를 얼마나 따를지. 높을수록 참조 속 물건이 복사될 위험 |
| 제품 크기 | 슬라이더 | 0.2~0.8, 기본 0.65 | 캔버스 대비 제품 크기 |
| 가로 / 세로 위치 | 슬라이더 | 0.25~0.75, 기본 0.5 | 제품 중심 위치 (정규화 좌표) |

고정값(화면에 없음): 캔버스 512×512, guidance 7.5, negative prompt `text, watermark, distorted product`, GPU fp16. 생성 프롬프트는 **단계 2의 영어 문장**(번역문)이다.

옵션을 하나라도 바꾸면 기존 결과를 비우고 "다시 Generate" 안내를 띄운다. 제품이 캔버스 밖으로 나가면 자르지 않고 오류를 낸다.

`DemoService.generate(product, query, session, selected, canvas=CanvasConfig(product_scale, center_xy), options=GenerationOptions(mode, steps, seed, adapter_scale, explicit_fallback), user_mask)` → `DemoOutput`.

### 단계 5. 결과 표시 · 다운로드

| 표시 | 내용 |
|---|---|
| 상태 문구 | 예: `REAL · reference · 제품 내부 픽셀 차이 0` (fallback이면 사유 추가) |
| 추출·배치한 제품 | RGBA 512×512 |
| 보존 마스크 | 흰색=제품(그대로 둘 영역) |
| 재생성 마스크 | 흰색=SD가 새로 그리는 영역 |
| 결과 이미지 | 최종 합성 512×512 |
| 다운로드 | 결과 PNG, 메타데이터 JSON (별도 버튼) |
| 메타데이터 보기 | 접이식 JSON (상태, 모델 revision, seed, 선택한 참조 ID/해시, 실험군 등) |

결과는 서버의 `output_dir/<REAL-uuid>/`에 `result.png`, `metadata.json`, `original.png`, `selected_reference.png` 등으로 저장된다. 자동 삭제하지 않는다.

항상 보여야 하는 경고: **"참조 제품/문구가 결과에 복사될 수 있습니다."** (실제로 청포도 참조 사진의 포도가 배경에 옮겨진 사례가 있었다.)

### 기타

- **메모리 해제 버튼**: `DemoService.release()`. 검색·생성·배경 제거·번역 모델을 모두 내린다.
- 모델 연산은 한 번에 하나씩(동시성 1, 대기열 8). 여러 사용자가 동시에 누르면 순서대로 처리된다.

## 3. 새 웹에서 백엔드 연결 방법

REST API가 구현되어 있다: `server.py` (FastAPI, `src/adstyle/demo/api.py`). 엔드포인트·실행법·화면 흐름은 [WEB_FRONT](WEB_FRONT.md). 웹 프론트는 [M4KE-boaz/Front](https://github.com/M4KE-boaz/Front)의 `m4ker_input.html`이다. Gradio 내부 API(`api_open=False`)는 계속 외부 호출이 막혀 있다.

지켜야 할 보안 규칙(현재 앱과 동일): 모델/인덱스 경로는 서버 설정에서만 정하고 사용자 입력으로 받지 않는다. 참조는 순번으로만 고른다. 업로드 크기·형식을 서버에서 다시 검사한다. 원본 갤러리 폴더를 정적 파일로 공개하지 않는다(썸네일은 복사본으로 제공). localhost 단일 사용자용이며 인증이 없으므로 외부 공개 시 인증을 추가해야 한다.

## 4. 실행 환경별 차이

| 환경 | 설정 파일 | 검색 | 생성 | 한국어 |
|---|---|---|---|---|
| Mac / CPU | `configs/demo-cpu-pilot.json` (파일럿 adapter 1개) | O | X (버튼 비활성) | 설정 추가 시 O |
| Mac / CPU, 버전 비교 | `configs/demo-versions-cpu.json` (원본·10k·20k·40k·60k) | O | X (버튼 비활성) | 설정 추가 시 O |
| GPU 서버 | 서버의 `results/clip-pilot-20261112/demo-lora126.json` + `--gpu-approved` | O | O | O |

켜고 끄는 방법은 [DEMO_OPERATIONS](DEMO_OPERATIONS.md), GPU 없는 환경 준비는 [CPU_DEMO](CPU_DEMO.md).

## 5. 현재 한계

- 검색 대상은 학습에 쓰지 않은 test 1,266장뿐이다.
- 검색 품질 수치는 Qwen 캡션 기준 proxy이며 사람 평가는 없다 ([CLIP_PILOT_001](CLIP_PILOT_001.md)). 버전별 수치는 [CLIP_DATA_001](CLIP_DATA_001.md).
- 번역 품질, 생성 품질(그림자·조명 자연스러움)은 사람 검토 전이다.
- 실제 사용자 제품 사진으로는 생성을 검증하지 않았다.
