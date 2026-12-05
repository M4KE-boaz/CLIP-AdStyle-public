# 로컬 통합 시연

> GPU 없이(Mac/CPU) 실제 LoRA 검색 데모를 돌리는 방법은 [CPU_DEMO](CPU_DEMO.md). 생성은 NVIDIA CUDA 환경에서만 된다.

Phase 4는 기존 검색·제품 처리·생성 API를 연결한다. 학습 CLI를 호출하거나 모델을 다시 학습하지 않는다. 실행 상태는 **CPU_MOCK 시연 완료**, **실제 제품 rembg CPU 처리 확인**, **실제 학습된 CLIP/BG60K 검색과 SD/IP 생성 BLOCKED**다. mock 검색은 작은 무작위 CLIP과 합성 gallery이며 광고 스타일 품질을 보여 주는 결과가 아니다.

## 실행

현재 저장소 루트에서:

```bash
.venv/bin/python -m pip install -e '.[dev,clip,ui,rembg-cpu]' -c constraints/demo-cpu-tested.txt
.venv/bin/python app.py --mock
```

브라우저에서 `http://127.0.0.1:7860`을 연다. `--mock`은 `results/demo/assets`에 작은 합성 fixture와 demo index를 최초 한 번 만들며 optimizer, 학습 스크립트, 다운로드를 실행하지 않는다. 투명 PNG 예제는 `results/demo/assets/product.png`다. 사용자 사진은 `data/demo/product_test.png`를 업로드할 수 있다. RGB 사진은 기존 `checkpoints/rembg/u2netp.onnx`가 필요하다. 파일이 없으면 직접 만든 mask를 업로드하거나 기존 alpha를 가진 PNG를 사용한다. mock에서도 제품 분리를 임의 사각형으로 대신하지 않는다.

1. 제품 파일을 업로드하고 원본 미리보기를 확인한다. 단일 PNG/JPEG/WebP, 20 MB/20 megapixel 제한이다.
2. 영어 스타일 문장을 입력하고 **Search Top-5**를 누른다. 이 버튼은 SD를 호출하지 않는다. query의 77-token 초과는 검색 API가 거절하며 한국어 번역/동등 품질은 미지원이다.
3. 점수와 썸네일을 보고 dropdown에서 한 장을 선택한다. 기본은 Top-1이다. cosine score는 확률이나 품질 점수가 아니다.
4. 생성 방식과 steps/seed/adapter scale/제품 크기·위치를 선택하고 별도의 **Generate**를 누른다. 제품이 밖으로 나가면 crop하지 않고 오류 안내한다.
5. 원본/참조/추출 제품/두 mask/결과를 비교한다. PNG와 metadata JSON 다운로드는 서로 분리되어 있다. mock PNG에는 원본 제품을 덮지 않는 외부 배너를 붙이며 파일명도 `CPU_MOCK_preview.png`다.

`app.py`를 `--mock` 없이 실행하면 [demo config](../configs/demo.json)를 읽는다. 현재 기본 설정에서는 준비되지 않은 검색·실생성을 BLOCKED로 안내하고 생성 버튼/reference 옵션을 비활성화한다. 모드 전환을 숨겨진 mock fallback으로 구현하지 않았다.

모델/인덱스 변경 시 앱을 재시작한다. 입력/선택/옵션 변경은 기존 결과 미리보기를 비운다. 동일 서버에서 모델 연산은 직렬화하며 세션별 검색 선택은 `gr.State`로 분리한다. 앱은 로컬 단일 사용자 시연용이며 인증된 다중 사용자 서비스가 아니다.

## 실제 기능을 위한 준비물

| 기능 | 필요한 로컬 자료/조건 | 현재 상태 |
|---|---|---|
| 제품 배경 제거 | 사용자 사진, 승인된 u2netp ONNX, rembg/onnxruntime | REAL CPU 처리 확인 |
| 학습된 CLIP 검색 | pinned OpenAI ViT-B/32 snapshot/processor 및 adstyle_source.json, 실제 trained adapter/adstyle_adapter.json, 전체 재임베딩한 gallery index와 BG60K 원본 파일 | BLOCKED; raw imgs_4만으로 검색 index가 준비된 것은 아님 |
| text-only 생성 | SD1.5 inpainting 로컬 weights/config/revision, 호환 Diffusers/Torch, NVIDIA CUDA, 사전 GPU 승인 | BLOCKED; 모델/실행 환경 미준비 |
| reference 생성 | SD1.5 IP-Adapter weight + ViT-H image_encoder, pinned revision, 현재 모델·버전과 일치하는 REAL/GO smoke report | BLOCKED; 실제 성공 근거 없음 |
| 원본 재합성/저장 | 검증된 ProductCanvas와 background | CPU_MOCK E2E PASS; 실제 사용자 제품 내부 픽셀 차이 0 |

`configs/demo.json`의 `model_paths`는 공개 `ModelPaths` 필드를 사용한다. 예를 들어 다음 형태를 **실제** 경로/해시로 채운다. 모델 입력 경로는 사용자 텍스트에서 받지 않는다.

```json
{
  "base_model_id": "openai/clip-vit-base-patch32",
  "base_model_revision": "PINNED_40_HEX_COMMIT",
  "processor_revision": "PINNED_40_HEX_COMMIT",
  "local_base_dir": "checkpoints/clip-vit-base-patch32",
  "adapter_path": "checkpoints/clip-pilot/adapter",
  "adapter_sha256": "ACTUAL_SAFETENSORS_SHA256",
  "is_mock": false
}
```

한국어 질의(선택): `"translation_model": "Qwen/Qwen3-VL-4B-Instruct"`, `"translation_revision": "<40-hex>"`를 추가하면 한글 질의를 로컬 HF cache의 Qwen으로 영어 번역한 뒤 검색·생성에 사용한다(다운로드 없음, GPU 약 9GB). 상태 줄에 `번역: 원문 → 영어`를 표시한다. 두 필드가 없으면 한글은 기존처럼 거절된다. 근거는 [DECISIONS](DECISIONS.md) ADR-022.

`index_path`에는 해당 adapter로 새로 계산한 index 디렉터리, `sd_dir/sd_revision/ip_dir/ip_revision`에는 검증된 로컬 모델을 지정한다. 파일 계약과 실제 학습/재색인 명령은 [RETRIEVAL_PIPELINE](RETRIEVAL_PIPELINE.md), SD/IP 모델 구성은 [GENERATION_COMPATIBILITY](GENERATION_COMPATIBILITY.md)를 따른다. 이 통합 단계는 그 학습·다운로드 작업을 대신 실행하지 않는다.

승인받은 GPU/가중치가 준비되면 기존 `scripts/generation_smoke.py --real ... --mode reference --gpu-approved`로 별도 1회 smoke를 수행한다. 성공한 `report.json` 경로를 `reference_validation`에 지정한다. 앱은 report의 REAL/GO, 결과 metadata의 reference/effective mode/무-fallback, SD/IP revision, model-index/IP weight/image-encoder config hash, 설치된 Torch/Transformers/Diffusers 버전을 대조한다. mock 보고서나 이전 버전 성공은 reference 활성화 근거가 아니다. 제공자가 관리하는 로컬 revision/source를 신뢰하며 모든 SD tensor bytes의 원본 출처를 온라인 인증하지는 않는다.

사전 승인 후의 실행 예시(이번 단계에서 **미실행**):

```bash
.venv/bin/python app.py --config configs/demo.json --gpu-approved
```

`--gpu-approved`는 이미 받은 승인을 기록하는 operator 인자이며 UI의 자동 승인 버튼이 아니다. reference 검증이 없더라도 준비된 CUDA text-only는 독립 선택 가능하다. reference 실패 후 text-only 재시도는 checkbox를 사용자가 선택한 경우에만 허용한다. 결과 상태에 실패 사유와 fallback을 표시하고 metadata의 `experiment_group=fallback_text_only`로 별도 분류한다. 실실험 결과로 mock을 반환하지 않는다.

## 메모리·파일 경계

- CLIP은 CPU에 lazy load/cache한다. 검색 전 SD cache를 닫고, 생성 전 CLIP cache를 비운다. 반복 생성은 SD backend를 재사용한다. 오류 시 SD backend는 기존 구현대로 해제한다. 메모리 해제 버튼은 CLIP/SD/rembg 세션을 함께 비운다.
- 앱은 `127.0.0.1`, `share=False`, analytics 비활성, queue 한도8, 모델 연산 동시성1이다. 이미지 공유 버튼을 제거했다. 브라우저에 checkpoint 경로나 임의 파일 탐색 입력을 제공하지 않는다.
- Gradio 업로드 cache `.cache/gradio-demo` 안의 검증된 경로만 제품/마스크 입력으로 읽는다. 절대 경로 전달/심볼릭 링크 탈출, 손상·애니메이션 이미지, 과대 byte/pixel 입력을 거절한다. 사용자 파일명으로 출력 경로를 만들지 않고 UUID 디렉터리를 만든다.
- Top-5 선택은 server-side SearchSession의 순번이다. 현재 index membership, index metadata hash와 원본 reference bytes hash를 재검사한다. widget에서 받은 임의 path를 IP-Adapter에 전달하지 않는다.
- 실제 참조를 미리보기에서 확대하더라도 생성에는 index가 가리킨 원본 파일의 RGB pixels를 다시 읽어 전달한다. 검색 embedding을 생성 조건에 넣지 않는다.
- raw gallery는 Gradio allowed_paths에 열지 않는다. 미리보기는 PIL로 cache에 복사하고 다운로드는 전용 output 디렉터리만 허용한다. `.git/checkpoints/.venv`는 block한다. 로컬 사용자가 다운로드하도록 내보낸 결과/metadata에는 프로젝트 상대 provenance 경로가 포함된다.
- Gradio 임시 cache는 주기적으로 정리하며 저장 결과 `results/demo/.../outputs`는 직접 정리할 때까지 유지한다. 앱은 사용자 결과를 자동 덮어쓰기/삭제하지 않는다.

외형 보존은 리사이즈·배치된 foreground의 불투명 내부를 기준으로 한다. 원본 해상도와의 완전 동일성을 주장하지 않는다. 사실적인 접촉 그림자/배경 조명, 경계 자연스러움은 다른 문제다. reference의 제품/문구 content leakage 위험은 UI와 metadata에 표시하고 사람 검토를 요구한다.

## CPU 및 실제 브라우저 검증

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/validate_setup.py
.venv/bin/python scripts/demo_smoke.py
# 이미 설치된 Chrome을 사용하며 브라우저 바이너리를 다운로드하지 않음:
.venv/bin/python -m pip install -e '.[ui-test]' -c constraints/demo-cpu-tested.txt
.venv/bin/python scripts/demo_smoke.py --browser --clip-run results/clip/phase3-verified --product data/demo/product_test.png
```

다른 Chrome/Chromium 위치는 `--browser-executable`, 사용 가능한 test port는 `--port`로 지정한다. browser smoke는 테스트 서버를 열고 끝나면 닫는다. 기존 모델/실데이터가 없어도 synthetic default는 실행된다. `--product`는 사용자가 허가한 로컬 파일에만 지정한다. 제품을 인터넷으로 업로드하지 않는다.

실제 완료 근거는 `results/demo/phase4-adapter/report.json`이다. 기존 Phase 3 CPU_MOCK LoRA adapter/index를 재학습 없이 로드하여 synthetic/실제 사용자 제품 각각 검색·선택·합성·저장 및 동일 seed 재현성을 확인했다. 이 adapter는 실 pretrained 학습 결과가 아니다. 브라우저는 실제 파일 업로드, Top-2 선택, reference **MOCK wiring**, PNG/JSON 다운로드, 빈 질의 오류를 실행했다. 브라우저 JS 오류0, 금지 파일 접근403이었다.

- `results/demo/phase4-adapter/ui-search.png`
- `results/demo/phase4-adapter/ui-generated.png`
- `results/demo/phase4-adapter/ui-input-error.png`
- `results/demo/phase4-adapter/user_product-comparison.png`
- `results/demo/phase4-adapter/ui-config-snapshot.json` (Gradio Infinity/callable defaults는 문자열로 기록)

전체 테스트는 **104 passed, 1 skipped**. skip은 기존 Diffusers mask runtime probe이며 실제 SD/IP 성공으로 대체하지 않는다. UI 의존성은 Gradio6.17.3, Pillow12.3.0, 기존 Torch2.15.0/Transformers4.57.6/PEFT0.21.2다. Gradio와 기존 Pillow13/HF hub 고정의 충돌 때문에 호환되는 UI 환경을 [demo constraints](../constraints/demo-cpu-tested.txt)에 따로 기록했다. 기존 Phase 2/3 constraints는 당시 실행 기록으로 보존하며 현재 UI 설치 시 함께 적용하지 않는다. Pillow 변경 뒤 기존 생성·검색·데이터 테스트도 통과했다. Gradio 내부의 Starlette HTTP_422 상수 deprecation warning은 남아 있으나 해당 HTTP/browser 테스트는 통과했다.

공식 Gradio [Blocks API](https://www.gradio.app/docs/gradio/blocks), [Gallery API](https://www.gradio.app/docs/gradio/gallery), [소스](https://github.com/gradio-app/gradio/blob/main/gradio/blocks.py)를 참고했다. 문서 웹 fetch 일부가 실패하여 설치된 6.17.3의 `Blocks.launch/Gallery/File/Image/queue` signature를 직접 확인했고 실제 launch/이벤트/다운로드로 검증했다.

## 네 담당자의 통합 경계

| 담당 | 소유 API/파일 | D/UI가 의존하는 계약 |
|---|---|---|
| A data/caption | manifest/caption/split, raw 이미지, mask QC | ID·상대경로·group/SHA·is_mock; 원본 자료 보존 |
| B CLIP/search/evaluation | ModelPaths/SearchResult/retrieve_styles, index 및 adapter provenance | score 정렬·Top-k·존재하는 경로·revision 검증; UI에서 train 호출 금지 |
| C generation | CanvasConfig/ProductCanvas/GenerationOptions/GenerationResult, prepare_product/generate_ad/save_result | alpha/mask 극성·원본 합성·status/effective mode/fallback; 실제 파일/PIL reference |
| D integration | DemoConfig/DemoService/SearchSession/DemoOutput, app.py, demo_smoke | 입력 검증·세션·준비 상태·모델 수명·예외 안내·저장/스냅샷 |

브랜치 병합 시 B/C 공개 타입은 공통 ARCHITECTURE/DATA_CONTRACT와 동시에 갱신하고 D의 통합 테스트를 실행한다. `configs/demo.json`은 UI의 operator 설정, `configs/clip_train.yaml`은 학습 설정이다. UI는 학습 설정을 변경하거나 학습 실행을 트리거하지 않는다.

이번 세션에 띄워 둔 `http://127.0.0.1:7860`은 `results/demo/phase4-adapter/app-config.json`으로 기존 mock LoRA/index를 사용한다. 같은 상태의 재시작 명령은 다음과 같다:

```bash
.venv/bin/python app.py --config results/demo/phase4-adapter/app-config.json --port 7860
```

이 config와 실험 산출물은 Git 제외다. 새 checkout은 먼저 `app.py --mock`으로 학습 없이 재생성 가능한 mock fixture를 사용한다.
