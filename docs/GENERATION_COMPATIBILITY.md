# 생성 조기 기술검증 — 2026-11-11

**실제 SD1.5/IP-Adapter 기술 판정: NOT_TESTED.** 이번 범위는 CPU 제품 처리와 mock diffusion 연결 검증이다. GPU 승인·CUDA 환경·SD/IP 가중치가 없으므로 모델 결합이나 생성 품질에 GO를 주지 않는다. 실제 rembg 실행 결과는 아래 실행 기록에 별도로 구분한다.

## 구성과 근거

| 구성 | 선택 / 확인 상태 |
|---|---|
| Python / CPU 데이터 stack | Python 3.13.2, Pillow 13.0.0, NumPy 2.5.4; 실행 환경 기록 참조 |
| Torch / Diffusers / Transformers | 현재 미설치; CUDA 실행 및 설치 버전 API 검사 NOT_TESTED |
| SD | `stable-diffusion-v1-5/stable-diffusion-inpainting`; 로컬 pipeline 디렉터리 + 40자리 revision 필수 |
| SD 구조 검사 | UNet in_channels=9, cross_attention_dim=768; 다른 모델로 자동 대체하지 않음 |
| IP-Adapter | `h94/IP-Adapter`, `models/ip-adapter_sd15.safetensors` 선택; 로컬 weight 미준비 |
| image encoder | 같은 repo의 `models/image_encoder`, CLIPVisionModelWithProjection, hidden_size=1280, projection_dim=1024, patch_size=14, image_size=224 |
| dtype / device | CPU geometry는 Pillow/NumPy; 실제 smoke는 승인된 CUDA + float16 기본 (float32 옵션). MPS 실모델 미지원 |
| VRAM / 실생성 시간 | 미측정. 24GB는 목표 환경이며 적합성 보장 아님 |
| rembg / ONNX Runtime | rembg 2.0.87 / onnxruntime 1.31.1; local U²-Net ONNX, CPUExecutionProvider. 모델 다운로드는 파이프라인에 포함하지 않음 |

SD1.5 IP-Adapter weight의 존재와 encoder 구성을 [공식 weight 목록](https://huggingface.co/h94/IP-Adapter/tree/main/models), [encoder config](https://huggingface.co/h94/IP-Adapter/blob/main/models/image_encoder/config.json)에서 확인했다. 이 확인은 SD inpaint와의 실제 결합 성공 증거가 아니다. safetensors weight를 로컬에서 읽고 encoder를 명시적으로 등록한다. 검색 CLIP의 512D 벡터는 입력하지 않는다.

## 마스크 규칙·버전 검증

[Diffusers v0.35.1 Inpainting API](https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/stable_diffusion/inpaint)와 [현재 API](https://huggingface.co/docs/diffusers/en/api/pipelines/stable_diffusion/inpaint)는 흰색을 재생성, 검정색을 유지로 정의한다. [IP-Adapter 사용 문서](https://huggingface.co/docs/diffusers/v0.35.1/en/using-diffusers/ip_adapter)는 실제 이미지를 ip_adapter_image로 전달한다.

문서 확인 버전과 설치 검증을 구분한다. `compatibility_report()`는 설치된 버전을 기록하고 `StableDiffusionInpaintPipeline.__call__`의 mask/image/IP/seed 관련 인자와 loader/unloader 메서드를 검사한다. 가중치 없이 VaeImageProcessor로 검정→0, 흰색→1을 확인한다. 현재 라이브러리 부재로 이 runtime probe는 NOT_TESTED이며 pytest에서도 이유를 표시하여 skip한다. CPU 자체 inversion/결과 전달 테스트는 통과해야 한다. 임의 최신 버전을 검증된 조합으로 고정하지 않는다.

## CPU 제품 처리 계약

- `extract_foreground`: EXIF 정규화 → 사용자 white-product mask, 기존 alpha 또는 rembg 중 명시적인 경로. 크기 불일치는 거절하며 mask를 조용히 늘리지 않는다. RGB 입력에 분리 수단이 없거나 rembg가 실패하면 명시적 오류.
- rembg 결과에서 **alpha만** 취하고 RGB는 원본을 사용한다. 가방 실측에서 내부 alpha가 대부분 254였으므로 rembg confidence만 low≤5→0, high≥250→255로 정리한다. 사용자 mask/기존 RGBA에는 이 보정을 적용하지 않는다. 경계 중간값은 soft alpha로 유지한다. local custom session의 모델 resolver를 재정의하여 원격 다운로드 경로를 차단한다. session은 객체 안에 cache하며 CPU provider만 지정한다. [rembg custom session 원본](https://github.com/danielgatis/rembg/blob/main/rembg/sessions/u2net_custom.py)을 참고했다.
- `prepare_product`: 투명 여백만 crop, 종횡비 유지, 512×512 기본 캔버스의 65% 범위에 중앙 배치. 실제 크기는 정수 반올림하며 scale_xy를 기록한다. bounds 밖 배치는 오류로 처리하고 제품을 자르지 않는다.
- premultiplied alpha resampling으로 투명 RGB 경계 번짐을 줄인다. 선택적 feather는 부분 alpha 경계만 다듬고 0/255 영역은 바꾸지 않는다. binary keep mask는 alpha>0 전체를 보호하며 repaint=255-keep다.
- `composite_product`: 생성 배경 위에 배치된 원본 foreground를 alpha composite. 불투명 내부의 최대 RGB 차이=0을 검사한다. 원본 파일과 resize 후 픽셀 동일성을 주장하지 않는다. 반투명 경계는 배경과 혼합되므로 동일성 대상이 아니다.
- 접촉 그림자나 조명 일치는 CPU 합성으로 보장하지 않는다. 실생성 후 별도 사람 검수 대상이다.

## 모델 경계와 fallback

`SDInpaintBackend`는 최초 요청에만 로컬 pipeline을 load하고 재사용한다. IP-Adapter도 로드 상태를 기억한다. text-only로 전환할 때 adapter를 unload하여 A 조건을 분리한다. failed load가 attention을 일부 수정했을 수 있으므로 pipeline cache를 버린 뒤에만 fallback을 시도한다. 모델은 frozen eval/inference 모드이며 학습 코드가 없다.

`generate_ad(..., backend=...)`는 reference 실패를 ERROR/BLOCKED로 기록한다. `GenerationOptions(explicit_fallback=True)`에서만 text-only로 다시 실행하고 requested_mode/effective_mode/fallback_reason을 남긴다. 실제 reference 실패 후 fallback 결과는 reference GO가 아니다. CLI의 실모델 smoke는 1회 생성으로 제한하므로 자동 fallback은 금지한다. 필요하면 승인된 별도 text-only smoke를 실행한다. 검증 전 text-only도 성공했다고 부르지 않는다.

## CPU rembg 환경

사용자 사진 배경 제거를 위해 작은 `u2netp.onnx`만 준비했다. 크기 4,574,861 bytes, SHA-256 `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8`. [rembg 공식 모델 소스](https://github.com/danielgatis/rembg/blob/main/rembg/sessions/u2netp.py)의 배포 URL/MD5와 일치함을 확인했다. SD/IP-Adapter 가중치는 다운로드하지 않았다. 실제 다운로드 provenance는 `results/generation/rembg_model_provenance.json`이다.

```bash
.venv/bin/python -m pip install -e '.[dev,rembg-cpu]' -c constraints/generation-cpu-tested.txt
.venv/bin/python -m pip check
```

이 constraints는 실행한 Mac arm64 CPU 조합이며 CUDA 호환성 pin이 아니다. rembg 세션은 로컬 checkpoint가 이미 존재해야 한다.

## 재현 명령

합성 CPU 전체 흐름 (SD/IP/rembg 모델 로드 없음):

```bash
.venv/bin/python -m pytest tests/test_generation.py -q
.venv/bin/python scripts/generation_smoke.py --dry-run
```

사용자가 제공한 가방 사진의 **실제 CPU rembg + mock inpainting**:

```bash
.venv/bin/python scripts/generation_smoke.py --dry-run \
  --product data/demo/product_test.png \
  --rembg-model checkpoints/rembg/u2netp.onnx \
  --reference data/raw/bg60k_imgs_4/30224.png
```

제품 입력은 사용자 허가된 사진이며 BG60K `30224.png`는 참조 입력 검사에만 사용한다. 검색 모델로 선택한 결과가 아니며 다른 BG60K 이미지를 일괄 처리하지 않았다. 출력은 `results/generation/<run>/` 아래 cutout, canvas/keep/repaint mask, A/B 결과와 JSON이다. comparison PNG에는 CPU MOCK 표시가 있다. mock 이미지를 실제 SD 생성 결과로 사용하지 않는다.

이후 승인된 NVIDIA 환경에서만 실행할 **예시** (지금은 실행 금지):

```bash
.venv/bin/python scripts/generation_smoke.py --real --gpu-approved \
  --product data/demo/product_test.png --rembg-model checkpoints/rembg/u2netp.onnx \
  --reference data/raw/bg60k_imgs_4/30224.png --mode reference \
  --sd-dir checkpoints/sd15-inpainting --sd-revision ACTUAL_40_HEX_COMMIT \
  --ip-dir checkpoints/ip-adapter --ip-revision ACTUAL_40_HEX_COMMIT
```

revision placeholder는 실제 확인한 값으로 바꿔야 한다. `--gpu-approved`는 사용자 승인을 대신하지 않는다. 이 명령은 한 제품/한 조건/한 결과만 생성한다. A/B 실제 비교는 동일 seed/prompt/steps/placement/해상도 조건으로 각각 승인된 실행을 기록한다. reference 제품/문구의 content leakage, 스타일·자연스러움은 결과를 사람이 확인해야 한다. C(reference 제품 가리기)는 이번 필수 범위 밖이며 구현하지 않았다.

## 실행 기록

- 실제 명령: 위 사용자 제품 dry-run 명령을 CUDA_VISIBLE_DEVICES 빈 값/HF_HUB_OFFLINE=1/TRANSFORMERS_OFFLINE=1로 실행했다.
- 최신 보고서: `results/generation/20261111T104727Z-6bfe3596/report.json`, CPU 검사 PASS, 실제 diffusion 기술 판정 **NOT_TESTED**.
- rembg: 사용자 가방 사진을 실제 CPUExecutionProvider로 배경 제거했다. 최종 실행의 segmentation 구간 **1.342초**, 전체 smoke **1.557초**, 프로세스 peak RSS **452,296,704 bytes**. 최초 cold import/JIT 포함 실행은 약 27.9초였으므로 이 최종 수치를 cold-start 지연으로 해석하지 않는다. GPU VRAM은 미측정.
- 512×512 배치 후 불투명 제품 내부 **48,187 픽셀**에서 원본 배치 foreground와 결과의 최대 RGB 차이 **0**. text-only/reference 양쪽 **mock** 조건에서 확인했다. 이는 mask 분리의 의미적 정확성이나 SD 생성 품질을 보장하지 않는다.
- 시각 확인: 가방 본체와 손잡이·손잡이 내부 구멍이 분리됨. 가는 경계의 밝은 fringe와 원본 접촉 그림자 일부는 추가 사람 QC 대상이며 생성된 그림자/조명 검증은 하지 않았다.
- 산출물: `results/generation/20261111T104727Z-6bfe3596/user_product/product_cutout.png`, `comparison.png`, 각 조건의 canvas/foreground/keep/repaint/result/background PNG와 metadata JSON. 비교 패널에 CPU MOCK 표시.
- `.venv/bin/python -m pytest -q`: **75 passed, 1 skipped** (`results/generation/pytest-final.txt`). skip은 설치되지 않은 Torch/Diffusers/Transformers의 runtime mask probe. CPU 마스크 규칙·wrapper 전달·cache/fallback·픽셀 보존은 테스트 완료.
- `.venv/bin/python -m pip check`: PASS. Setup validator와 `git diff --check`도 통과.
- TDD 근거: `results/generation/tdd-red.txt`, 가방의 near-opaque(alpha 254) 회귀 `results/generation/alpha-red.txt` 후 수정.
- 입력 제품/참조/모델 SHA와 rembg provider는 report.json에 기록했다. 제품 사진·BG60K 원본은 수정하지 않았고 Git에서 제외했다. BG60K 전체 감사/검색·캡셔닝/CLIP 학습은 이번에 수행하지 않았다.

실제 CUDA/SD/IP-Adapter 테스트가 남아 있다. 성공적인 실제 smoke 전까지 reference generation은 GO가 아니며, text-only 실생성도 검증되지 않았다. 승인된 환경에서 실패하면 오류와 버전을 보존하고 별도로 검증한 text-only 또는 검색 전용 범위로 축소한다.
