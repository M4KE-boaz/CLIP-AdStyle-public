# 웹 프론트(m4ker) 연동

화면은 [M4KE-boaz/Front](https://github.com/M4KE-boaz/Front)(정적 HTML/JS)이고, 이 저장소의 `server.py`가 REST API를 제공한다. API는 [APP_PIPELINE](APP_PIPELINE.md)의 `DemoService`를 그대로 감싼 얇은 층(`src/adstyle/demo/api.py`)이라 검색·생성 규칙과 보안 규칙이 Gradio 앱(`app.py`)과 같다.

## 켜기

두 저장소를 같은 폴더에 나란히 clone 했다고 가정한다 (`./CLIP-AdStyle`, `./Front`). CLIP-AdStyle 루트에서:

```bash
# 1) 진단 모드: 모델 없이 화면 전체 흐름(검색→참조 선택→생성) 확인. 결과는 AI 생성 아님
.venv/bin/python server.py --mock --front-dir ../Front

# 2) Mac/CPU 실제 LoRA 검색 (생성 버튼은 '스타일 찾기'로 바뀌고 생성은 꺼짐)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python server.py \
    --config configs/demo-versions-cpu.json --front-dir ../Front

# → 브라우저 http://127.0.0.1:8000/   (API 문서: http://127.0.0.1:8000/api/docs)
```

`--front-dir`를 주면 Front를 같은 주소에서 함께 띄우므로 CORS 설정이 필요 없다. Front를 따로 띄워도 된다 (VS Code Live Server, `python -m http.server` 등). `localhost`/`127.0.0.1`의 모든 포트는 기본 허용이며, 그 밖의 출처는 `--allow-origin https://example.com` 으로 추가한다.

Front는 서버를 이 순서로 찾는다: 주소창 `?api=http://호스트:포트` (기억됨, `?api=reset`으로 초기화) → 페이지를 띄운 서버 → `http://127.0.0.1:8000`.

### GPU 서버에서 (생성까지)

[DEMO_OPERATIONS](DEMO_OPERATIONS.md)와 같고 포트만 8000으로 바꾸면 된다.

```bash
# Mac
ssh -L 8000:127.0.0.1:8000 <user>@<GPU_HOST>
# 서버 (~/workspaces/clip-adstyle-train, Front를 옆에 clone)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python server.py \
    --config results/clip-pilot-20261112/demo-lora126.json --gpu-approved --front-dir ../Front
# → Mac 브라우저 http://127.0.0.1:8000/
```

## 끄기

```bash
# 켠 터미널에서 Ctrl+C, 또는
lsof -ti tcp:8000 | xargs kill
lsof -i tcp:8000 || echo "꺼짐"
# GPU 서버: pkill -f "bin/python server.py" ; pgrep -af "server.py" || echo "꺼짐"
```

모델은 첫 요청 때 올라가 서버를 끌 때까지 남는다. 켜둔 채 비우려면 `POST /api/release`.

## API

모든 오류는 HTTP 400 + `{"error": "사람이 읽을 문장"}`.

| 메서드 | 경로 | 요청 | 응답 |
|---|---|---|---|
| GET | `/api/health` | – | `{ok, mock}` |
| GET | `/api/readiness` | – | `{mock, readiness:{search,text_only,reference,segmentation}, versions:[{label,name}], active_version, translation, limits, warning}` |
| POST | `/api/version` | `{name}` | `{active_version, label}` — 기존 검색 세션 전부 무효 |
| POST | `/api/search` | `{query}` | `{session_id, query, source_query, status, version, version_label, hits:[{rank, score, image_id, thumbnail_url}]}` |
| GET | `/api/search/{session_id}/reference/{i}` | – | JPEG (검증 후 다시 인코딩한 최대 512px 사본) |
| POST | `/api/generate` | multipart: `product`(파일), `mask`(선택), `query`, `session_id`(reference면 필수), `selected`, `mode`(`text_only`/`reference`), `steps`(1~50), `seed`, `adapter_scale`(0~1), `product_scale`(0.2~0.8), `center_x`·`center_y`(0.25~0.75), `fallback` | `{status, message, run_id, effective_mode, fallback_reason, result_url, metadata_url, foreground_url, keep_mask_url, repaint_mask_url, metadata}` |
| GET | `/api/outputs/{run_id}/{file}` | – | 생성 산출물 (허용 파일명만) |
| POST | `/api/release` | – | `{ok}` |

## 화면 흐름 (Front `m4ker_input.html`)

1. 페이지를 열면 서버를 찾고 `/api/readiness`로 상단 상태(연결됨 / 스타일 검색만 / 서버 꺼짐)와 안내를 표시한다.
2. 제품 사진 + 프롬프트(예시 스타일 카드는 영어 캡션을 넣음) → **생성하기**.
3. 프롬프트가 바뀌었으면 먼저 `/api/search`로 비슷한 광고 Top-5를 보여준다 (기본 1위 선택).
4. 생성이 가능한 서버면 `/api/generate` (기본: 참조 생성이 준비됐으면 `reference`, 아니면 `text_only`). 다른 참조를 누르고 다시 생성하기를 누르면 그 참조로 다시 만든다.
5. GPU가 없는 서버는 버튼이 **스타일 찾기**로 바뀌고 검색 결과만 넓게 보여준다. 사진 없이도 검색된다.

세부 설정(접이식): 생성 방식, 검색 모델 버전(2개 이상일 때), 제품 크기·위치, 참고 강도, 단계, 시드, 제품 마스크, 실패 시 text-only 재시도.

## 보안 · 제한

- 인증이 없는 localhost 단일 사용자용이다. `--host`를 바꿔 외부에 열면 경고를 출력한다. 외부 공개에는 인증을 따로 붙여야 한다.
- 경로는 서버 설정에서만 정한다. 클라이언트는 세션 ID와 순번만 보낸다. 서버 파일 경로는 응답에 넣지 않는다.
- 업로드는 20MB에서 스트리밍을 끊고, `load_upload`로 형식/픽셀 수를 다시 검사한 뒤 임시 파일을 지운다.
- 검색 세션은 서버 메모리에 최근 64개만 둔다 (재시작하면 다시 검색).
- 한국어 프롬프트는 설정에 `translation_model`이 있을 때만 된다 (GPU 설정은 있음, CPU 설정은 없음). 없으면 Front가 버튼을 막고 영어로 쓰라고 안내한다.

## 검증 (2026-11-16, Mac CPU)

- `tests/test_api.py` 5개 (CPU_MOCK fixture): readiness, 검색→썸네일→reference 생성→산출물, 400 오류/경로 차단, CORS, Front 정적 제공.
- 헤드리스 Chrome으로 Front 화면을 실제로 조작: CPU_MOCK에서 업로드→검색 5장→reference 생성→다른 참조로 재생성(제품 내부 픽셀 차이 0), `demo-versions-cpu.json` 실제 LoRA 검색(생성 BLOCKED 안내), 다른 포트(5500)에서 띄운 Front의 CORS, 서버 꺼짐 안내. 콘솔 오류 없음.
- GPU 서버 실제 생성은 이 연동으로는 **NOT_RUN**.

## 생성 비교 설정 (2026-11-17)

`POST /api/generate`의 추가 multipart 필드:

| 필드 | 기본값 | 범위/동작 |
|---|---|---|
| `enhance_prompt` | `false` | 생성 프롬프트·negative 보강, 검색 질의는 유지 |
| `feather_radius` | `0.0` | 0~4px, 기존 반투명 alpha 경계 처리 |

기존 호출은 추가 필드 없이 동작한다. 결과 metadata에 `source_prompt`, 실제 `prompt`,
`options.enhance_prompt`, `placement.feather_radius`를 기록한다.
[비교 설정/격자 사용법](GENERATION_FEEDBACK.md),
[실제 GPU 검증](generation-feedback/GPU_VERIFICATION.md)을 참고한다.
