# GPU 없이 데모 실행 (Mac / CPU)

**GPU 없이 되는 것:** 학습된 LoRA로 스타일 검색 Top-5, 제품 배경 제거(rembg), 한국어 질의 번역. **GPU가 필요한 것:** 배경 생성(SD1.5 inpainting / IP-Adapter). 생성 코드는 NVIDIA CUDA가 아니면 실행을 거부하므로(MPS 포함) CPU 환경에서는 Generate 버튼이 비활성화된다. 생성까지 보려면 [LOCAL_DEMO](LOCAL_DEMO.md)대로 GPU 서버에서 앱을 띄우고 포트를 연결한다.

## 실측 근거 (2026-11-12)

| 항목 | 환경 | 결과 |
|---|---|---|
| 영어 검색 (LoRA step126, test 1,266장) | Mac Apple M5 Pro, CPU, torch2.15.0 | **REAL**. 첫 질의 2.4초(모델 로드 포함), 이후 0.1초. 프로세스 peak RSS 1.1GB. Top-5가 GPU 서버 결과와 동일 |
| rembg 배경 제거 (u2netp) | 같은 Mac, CPU | 0.7초 / 512×512 |
| Gradio 앱 기동 | 같은 Mac | HTTP 200, 검색 READY, Generate 비활성 (의도된 동작) |
| 한국어 번역 + 검색 (Qwen3-VL-4B, bf16) | GPU 서버의 CPU만 사용 (`CUDA_VISIBLE_DEVICES=`, 8 threads) | 질의당 1.0~1.3초, peak RSS 약 9GB. 번역문·Top-5가 GPU 실행과 동일 |
| 한국어 번역 on Mac (MPS 자동 선택 / CPU) | Mac | **NOT_TESTED** (Qwen 가중치 미복사) |
| 전체 pytest | Mac CPU | 133 passed, 1 skipped (Diffusers 미설치 시 mask runtime probe skip) |

## 1. 환경 설치 (CPU, 다운로드 약 수백 MB)

```bash
.venv/bin/python -m pip install -e '.[dev,clip,ui,rembg-cpu]' -c constraints/demo-cpu-tested.txt
```

Mac arm64에서 검증한 고정 버전이다(torch2.15.0, transformers4.57.6, peft0.21.2, gradio6.17.3, Pillow12.3.0). Diffusers는 CPU 데모에 필요 없다.

## 2. 필요한 파일 (Git 미추적, 약 1.2GB)

| 로컬 경로 (저장소 기준) | 내용 | 크기 |
|---|---|---|
| `checkpoints/clip-vit-base-patch32/` | OpenAI CLIP ViT-B/32 revision `3d74acf9…`, `adstyle_source.json` 포함 | 595MB |
| `results/clip/qwen-main-pilot-001/checkpoint-000126/adapter/` | 파일럿 LoRA adapter (SHA `14f4ef73…`) | 1MB |
| `indexes/qwen-pilot-001-lora126-test/` | 위 adapter로 만든 test gallery 인덱스 | 3MB |
| `data/raw/bg60k_imgs_{4,9}/*.png` 중 인덱스에 있는 1,266장 | 검색 결과로 보여줄 원본 이미지 | 544MB |
| `checkpoints/rembg/u2netp.onnx` | 배경 제거 모델 | 4.4MB |

GPU 서버(`~/workspaces/clip-adstyle-train`)에서 복사한다. `<user>@<GPU_HOST>`는 팀 내부에서 공유하는 접속 정보로 바꾼다.

```bash
H=<user>@<GPU_HOST>:workspaces/clip-adstyle-train
rsync -az --partial $H/checkpoints/clip-vit-base-patch32 $H/checkpoints/rembg checkpoints/
rsync -az --partial $H/indexes/qwen-pilot-001-lora126-test indexes/
rsync -az --partial --relative $H/./results/clip/qwen-main-pilot-001/checkpoint-000126/adapter ./
.venv/bin/python -c "import json; [print(json.loads(l)['image_path']) for l in open('indexes/qwen-pilot-001-lora126-test/metadata.jsonl')]" > gallery.txt
rsync -az --partial --files-from=gallery.txt $H/ ./ && rm gallery.txt
```

전송이 중간에 끊기면 같은 명령을 다시 실행한다. 일부만 받은 체크포인트는 로딩 시 `local checkpoint source/checksum mismatch`로 거절되므로 조용히 잘못 로드되지 않는다(실제로 한 번 발생해 재전송으로 해결).

## 3. 실행

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python app.py --config configs/demo-cpu-pilot.json
```

브라우저에서 `http://127.0.0.1:7860`을 연다. 스타일 문장 입력 → **Search Top-5**. 제품 업로드와 배경 제거 미리보기는 되지만 Generate는 비활성이다. `--gpu-approved`는 붙이지 않는다. 끄는 방법과 확인 절차는 [DEMO_OPERATIONS](DEMO_OPERATIONS.md).

## 3-b. 학습 버전별 비교 (`configs/demo-versions-cpu.json`)

화면 왼쪽 위 **"검색 모델 버전"** 메뉴에서 버전을 고른다. 모든 버전의 검색 대상은 학습에 쓰지 않은 같은 test 1,266장이다.

| 버전 | 내용 | proxy test R@5 |
|---|---|---|
| `lora-60k` (기본) | train 60,145장, val 기준 최고 checkpoint | 0.724 |
| `lora-40k` | train 약 4만 장 | 0.733 |
| `lora-20k` | train 약 2만 장 | 0.703 |
| `lora-10k` | train 10,126장, rank 16 | 0.681 |
| `base` | 학습 안 한 원본 CLIP (비교용) | 0.196 |

추가로 필요한 파일(전부 `.gitignore` 대상)은 `indexes/versions/` 5개, 각 버전 adapter(`results/clip/qwen-data-{all,40k,20k}/…`, `results/clip/qwen-rank-r16/checkpoint-000474/adapter`), 그리고 test 이미지다. 서버에서 받으려면:

```bash
H=<user>@<GPU_HOST>:workspaces/clip-adstyle-train
rsync -az --partial $H/indexes/versions indexes/
for a in qwen-data-all/checkpoint-000938 qwen-data-40k/checkpoint-001872 qwen-data-20k/checkpoint-000624 qwen-rank-r16/checkpoint-000474; do
  rsync -az --partial --relative $H/./results/clip/$a/adapter ./
done
```

test 이미지는 2절의 `gallery.txt` 방법과 같다. 버전 index도 같은 test 1,266장을 가리키므로 추가로 받을 이미지는 없다.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python app.py --config configs/demo-versions-cpu.json
```

## 4. 한국어 질의 (선택)

기본 설정(`configs/demo-cpu-pilot.json`)은 영어만 받는다. 한국어를 쓰려면:

1. Qwen 가중치(약 9GB)를 로컬 HF cache에 둔다. 서버 캐시 복사: `rsync -az --partial <user>@<GPU_HOST>:.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct ~/.cache/huggingface/hub/` (또는 승인 후 `hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17`).
2. config 사본에 두 필드를 추가한다.
   ```json
   "translation_model": "Qwen/Qwen3-VL-4B-Instruct",
   "translation_revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17"
   ```
3. 같은 실행 명령에 `--config <사본>`을 지정한다.

번역기는 CUDA → MPS(Mac GPU, fp16) → CPU(bf16) 순으로 자동 선택한다. 메모리는 약 9GB가 필요하므로 16GB 이상 권장. 첫 번역은 모델 로드로 수 초 더 걸린다. 번역 품질의 사람 평가는 없다(ADR-022).

## 생성이 CPU에서 안 되는 이유

`SDInpaintBackend`가 `device != 'cuda'`이면 `ModelUnavailable`을 던지고, 데모 서비스도 `torch.cuda.is_available()`을 요구한다. SD1.5를 CPU로 돌리면 이미지당 수 분이 걸리고 MPS 경로는 검증된 적이 없어 의도적으로 막혀 있다. 생성 모듈은 C 담당 영역이므로 MPS 허용은 별도 합의·검증 작업이다.
