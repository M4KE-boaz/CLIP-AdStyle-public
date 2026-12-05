---
name: reference-ad-generation
description: "rembg 제품 분리, SD1.5 Inpainting, 실제 광고 이미지의 IP-Adapter 조건, 보호 마스크와 원본 제품 합성을 구현하거나 검토할 때 적용한다. CLIP 학습·검색 또는 데이터 캡셔닝만 하는 작업에는 적용하지 않는다."
---

# 참조 광고 기반 배경 생성

## 입력과 출력

- 입력: 사용 허가된 제품 사진, 선택적 사용자 마스크, 검색으로 선택한 실제 광고 이미지 1장, 영어 스타일 문장, seed·생성 설정.
- 출력: ProductCanvas, 배경 생성 결과와 원본 제품 재합성 이미지, 모델/참조/배치/마스크/설정 metadata와 명시적 실행 상태.
- 공개 인터페이스는 [ARCHITECTURE](../../../docs/ARCHITECTURE.md), 상태·provenance는 [DATA_CONTRACT](../../../docs/DATA_CONTRACT.md), 실행 제한은 [COST_AND_RISKS](../../../docs/COST_AND_RISKS.md)를 따른다.

## 절차

1. `prepare_product`에서 EXIF orientation, RGB/RGBA, 크기, 투명 여백을 정규화한다. rembg alpha와 이진 foreground keep mask를 구분한다. rembg 실패 시 사용자 제공 마스크 또는 명시적 오류로 처리한다.
2. 512×512 기본 캔버스에 종횡비를 보존해 제품을 배치하고 placement 변환을 기록한다. 잘림·out-of-bounds를 검사한다. 원본 픽셀 보존의 비교 기준은 이 배치 변환을 적용한 foreground이며, 리사이즈 전 원본과 픽셀 동일성을 주장하지 않는다.
3. Diffusers 설치 버전에서 inpaint mask의 흰색=재생성, 검정색=유지 규칙을 확인한다. 제품 keep mask로부터 배경 repaint mask를 만든다. 이진 mask는 nearest neighbor로 리사이즈하고 feathered alpha와 혼동하지 않는다.
4. `stable-diffusion-v1-5/stable-diffusion-inpainting`을 frozen 상태로 사용한다. 설치된 Torch/Diffusers/Transformers API, checkpoint revision·라이선스, dtype/device를 확인한다. SDXL로 임의 변경하거나 SD를 fine-tuning하지 않는다.
5. SD1.5 호환 `h94/IP-Adapter` 계열의 실제 weight 파일·subfolder·image_encoder를 확인하고 기록한다. `ip_adapter_image`에는 선택된 실제 참조 이미지 파일을 로드해 전달한다. CLIP 검색 embedding을 IP-Adapter 입력으로 전달하지 않는다.
6. text-only와 reference-conditioned backend를 분리하고 `ip_adapter_scale`을 설정으로 노출한다. 모델은 lazy load/cache한다. 참조 경로 실패 시 text-only는 명시적으로 선택된 fallback 모드이며 실패한 reference 결과를 성공으로 바꾸지 않는다.
7. 배경 생성 후 원본 foreground를 alpha composite한다. 불투명 제품 내부 픽셀 보존과 경계/그림자/조명 자연스러움을 별도로 확인한다. feathering은 제품 내부를 손상하지 않게 제한한다.
8. 동일 제품·문장·seed·해상도·steps 조건에서 text-only와 IP-Adapter를 비교한다. 참조의 제품/문구가 결과에 복사되는 content leakage를 기록한다. 실제 smoke 후에만 `GO`; 실패는 `NO-GO`, 미실행은 `NOT_TESTED`로 기록한다.

## 재사용 명령

저장소 루트에서 현재 설정 검증:

```bash
.venv/bin/python scripts/validate_setup.py
.venv/bin/python -m pytest -q
git diff --check
```

아래 CLI는 구현되어 있다. 기본 dry-run은 합성 제품과 mock diffusion을 검사한다. `--product`와 로컬 `--rembg-model`을 명시하면 사용자 사진의 CPU 배경 제거를 함께 검사한다:

```bash
.venv/bin/python scripts/generation_smoke.py --help
.venv/bin/python scripts/generation_smoke.py --dry-run
```

`--dry-run`은 diffusion을 mock으로 실행한다. 로컬 rembg만 명시적으로 선택 가능하며 모델 다운로드나 GPU 호출은 하지 않는다.

## 성공 체크와 실패 처리

- CPU mock backend로 mask inversion, 크기 불일치, RGB/RGBA/EXIF, 투명 경계, 배치, 합성 내부 픽셀 차이, seed·설정 전달, 파일 저장, fallback 표시를 검증한다.
- [GENERATION_COMPATIBILITY](../../../docs/GENERATION_COMPATIBILITY.md)에 정확한 버전/weight/image_encoder/mask 규칙/오류와 실제 측정한 시간·peak VRAM을 적는다. 미측정 값은 미측정으로 남긴다.
- 24GB GPU 적합성은 가정이며 보장하지 않는다. OOM·API 충돌 시 오류를 보존하고 bounded smoke에서 중단한다. 검증된 text-only 또는 검색 전용 MVP로 축소하는 선택을 명시한다.
- [PLANS](../../../PLANS.md)에 CPU mock과 real 모델의 상태를 따로 기록한다. 상세 다음 작업은 [Prompt 2](../../../prompts/02_SD_IPAdapter_Early_Smoke.txt)를 따른다.

## 자원 절약

Mac에서는 CPU geometry와 mock 검증부터 수행한다. 가중치·rembg 모델의 자동 다운로드도 실모델 실행 준비에 포함해 승인 범위를 확인한다. 승인된 실모델 smoke는 1개부터 시작하고 Qwen·CLIP GPU 작업과 동시에 수행하지 않는다. 원본 사진·모델·출력을 Git에 넣지 않는다.
