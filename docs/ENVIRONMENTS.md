# 환경과 재현

## 로컬 CPU 개발

이번 환경에서 Python 3.13.2 / macOS arm64를 확인했다. 프로젝트 최소 Python은 3.11이나 다른 버전 호환성은 실행한 범위만 주장한다. 기본 의존성은 CPU 이미지/문서 테스트용이다. Phase 2에서 사용자 사진 배경 제거를 위해 CPU rembg/ONNX 환경을 추가하며, 이후 Phase 3에서 Torch2.15.0/Transformers4.57.6/PEFT0.21.2를 추가했다. Diffusers는 미설치다. 생성 검증 범위는 GENERATION_COMPATIBILITY, 검색 검증은 [RETRIEVAL_PIPELINE](RETRIEVAL_PIPELINE.md)에 기록한다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,clip,ui]' -c constraints/demo-cpu-tested.txt
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python scripts/validate_setup.py
```

constraints는 실제 통과한 CPU 환경 버전 기록이다. 임의 최신 ML 버전 고정이 아니다. macOS CPU/합성 fixture가 기본이다. MPS는 별도 지원 검사 전 학습/생성 가능하다고 가정하지 않는다.

## Linux CUDA (미검증 / 이후 승인된 단계)

NVIDIA 24GB 단일 GPU(3090/A5000 등)는 목표 환경이지 충분한 VRAM 보장이 아니다. Python/OS/driver/CUDA/Torch wheel/Transformers/PEFT/Diffusers/rembg 조합을 모델 공식 문서와 설치 환경에서 확인한다. 먼저 `nvidia-smi`, `python --version`, `python -m pip freeze`와 각 모델 API import/로컬 config 검사를 기록하고 소규모 smoke 후 별도 CUDA constraints를 만든다. Mac constraints를 CUDA에 그대로 복사하지 않는다. dtype, attention backend, batch/해상도, peak VRAM, elapsed seconds를 기록한다.

Qwen의 정확한 호환성 및 실행 보류 조건은 [DATA_PIPELINE](DATA_PIPELINE.md)에 기록한다. CLIP/SD/IP-Adapter 가중치 접근·weight/image_encoder 연결은 Phase 2/3에서 검증한다. 모델 이름만으로 호환성 성공을 선언하지 않는다.

## 디스크·캐시·라이선스

```bash
df -h .
du -sh data checkpoints indexes results .cache 2>/dev/null
```

아직 다운로드 크기/압축 해제 크기를 측정하지 않았다. ZIP 중앙 디렉터리의 크기와 파일 수를 먼저 검사하고 추출본·마스크·캐시·output 동시 보관 공간을 확보한다. HF 캐시는 `.cache/huggingface/`를 선택할 수 있고 Git 제외한다. local-only 모드와 HF_HUB_OFFLINE=1은 대형 자동 다운로드를 막는 수단이며 모델 파일 자체의 사용 허가는 별도로 확인한다.

BG60K 접근·이용허가와 각 모델 revision의 model card/license를 실행 전 기록한다. 사용자 제품 사진은 권한을 확인하며 외부 업로드/데이터 재배포 기능을 만들지 않는다. 공식 페이지를 읽는 것과 데이터 접근/라이선스 승인은 다르다.

Phase 2 CPU rembg 재현 환경은 `constraints/generation-cpu-tested.txt`에 별도 고정한다. SD/IP-Adapter용 CUDA 환경과 혼용하지 않는다. 상세 실행은 [GENERATION_COMPATIBILITY](GENERATION_COMPATIBILITY.md).

Phase 4는 Gradio6.17.3/Pillow12.3.0을 추가/조정했다. 기존 Torch/Transformers/PEFT 버전은 유지했다. UI 포함 현재 환경은 `constraints/demo-cpu-tested.txt`; 이전 constraints는 역사적 실행 환경이며 서로 함께 적용하지 않는다. Gradio6.x와 Pillow13 및 HF hub 제약 충돌은 설치 로그에 보존했고, 버전 조정 후 전체 테스트를 통과했다. Playwright는 선택적 브라우저 검사 도구이며 기존 로컬 Chrome을 사용해 브라우저 바이너리를 내려받지 않았다.
