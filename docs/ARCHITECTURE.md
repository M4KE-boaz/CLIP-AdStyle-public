# 구조와 공개 인터페이스

## 학습 흐름 (구현 상태는 PLANS 참조)

```mermaid
flowchart LR
  Z[BG60K ZIP + metadata] --> A[ZIP audit / 안전 추출]
  A --> M[manifest / mask QC / duplicate groups]
  M --> Q[Frozen Qwen 영어 스타일 pseudo-caption]
  Q --> V[Schema 및 사람 QC]
  V --> S[Group-disjoint train / val / test]
  S --> L[CLIP vision q_proj v_proj LoRA]
  T[Frozen CLIP text encoder] --> L
  L --> C[Adapter + provenance]
  C --> E[Gallery 전체 재임베딩]
  E --> I[NumPy index + ID mapping]
```

Qwen 캡션은 noisy pseudo-label이며 실제 스타일 정답이 아니다. full-image가 기본 대조군이다. 배경 전용 preprocessing은 mask 극성 검수 후 별도 실험으로만 사용한다. 같은 스타일의 다른 이미지가 in-batch false negative가 될 수 있어 masking/multi-positive 옵션과 평가를 분리한다.

## 추론 흐름

```mermaid
flowchart LR
  U[영어 스타일 질의] --> T[Frozen CLIP text embedding]
  T --> R[정규화 NumPy cosine Top-5]
  I[동일 provenance index] --> R
  R --> F[선택한 실제 광고 이미지 파일]
  P[제품 사진] --> A[rembg alpha / canvas / keep mask]
  A --> G[SD1.5 배경 Inpainting]
  F --> G
  U --> G
  G --> C[원본 foreground alpha composite]
  A --> C
```

IP-Adapter에는 광고 **이미지**를 전달한다. 검색 벡터는 전달하지 않는다. 검색 버튼과 생성 버튼을 분리한다. 학습에 쓰인 이미지가 포함된 demo gallery는 held-out evaluation gallery와 구분한다.

| 구성 | 학습 여부 | 담당 / 인터페이스 |
|---|---|---|
| data / caption | Qwen frozen | A: 파일 계약에 따른 JSONL |
| CLIP vision attention q_proj/v_proj LoRA | 이 adapter만 trainable | B: model/trainer |
| CLIP text/base/projection/logit_scale | frozen | B: embed/retrieve |
| rembg, SD1.5, IP-Adapter | frozen | C: product/generation API |
| app / utils / integration | 모델 학습 없음 | D: 서비스 조합 |

## 공개 API (generation/search/UI 구현)

```python
retrieve_styles(style_query: str, top_k: int, index_path: Path,
                model_paths: ModelPaths) -> list[SearchResult]
prepare_product(product_image: PIL.Image.Image,
                canvas_config: CanvasConfig, *, user_mask=None, remover=None) -> ProductCanvas
generate_ad(product_canvas: ProductCanvas,
            reference_image: PIL.Image.Image | None,
            style_query: str, generation_options: GenerationOptions, *, backend) -> GenerationResult
```

- `SearchResult`: image_id:str, image_path:Path, score:float, rank:int (1부터). descending score, tie는 image_id ascending. 반환 경로는 존재하는 파일. index 불일치/빈 질의는 명시적 오류.
- `ModelPaths`: base_model_id/revision:str, adapter_path:Path|null, adapter_sha256:str|null, processor_revision:str, local_base_dir:Path|null. CPU fixture 전용 is_mock/mock_seed도 명시 가능하다. None adapter는 base 대조군이다.
- `CanvasConfig`: width/height:int (기본 512), product_scale:float=0.65, center_xy:tuple[float,float]=(0.5,0.5), feather_radius:float=0.0. 원본 비율 유지, bounds 밖 배치는 오류.
- `ProductCanvas`: canvas_rgb:RGB image, foreground_rgba:RGBA image, keep_mask:L binary, repaint_mask:L binary, placement:{scale_xy,offset_x,offset_y,source_size,crop_box,placed_size,feather_radius}, alpha_source:str. 크기는 동일. alpha는 soft, keep는 hard. 배치 변환된 제품을 픽셀 보존 기준으로 사용.
- `GenerationOptions`: mode:text_only|reference, seed:int, steps:int, guidance:float, adapter_scale:float, device:str, dtype:str, explicit_fallback:bool. reference 모드에는 실제 reference_image가 필요하다.
- `GenerationResult`: image:Image|null, background:Image|null, metadata:dict, status:REAL|CPU_MOCK|BLOCKED|ERROR. effective_mode/fallback_reason은 metadata 안에 기록한다. 실패를 mock 성공으로 바꾸지 않는다.

## 실패 모드와 경계

모든 파일 경로·스키마는 [DATA_CONTRACT](DATA_CONTRACT.md). 모델 지연 로딩 및 CPU 가공/모델 실행을 분리한다. Qwen/CLIP/SD는 한 GPU에 동시에 올리지 않는다. ZIP/이미지 손상은 제외 사유, 극성 미확인은 mask dependent 경로 보류, Qwen 접근 실패는 BLOCKED, LoRA target 미발견은 오류, 낡은 index는 재구축 대상이다. IP-Adapter 실패 시 UI에 표시한 text-only fallback 또는 검색 전용 MVP로 간다. 제품 픽셀 보존과 접촉 그림자/조명 자연스러움은 별도 검증한다.

생성의 실제 구현·환경별 판정·재현 명령은 [GENERATION_COMPATIBILITY](GENERATION_COMPATIBILITY.md)를 따른다. SD/IP는 local-only lazy backend, CPU dry-run은 명시적 mock backend다.

CLIP 로딩·학습은 `CLIPBundle`/`TrainConfig`, 파일 join은 `StyleDataset`, NumPy index 생성은 `build_gallery(bundle, dataset, output)`, batch 질의는 `search(bundle, directory, query)`가 담당한다. `retrieve_styles`는 동일 모델을 1개 캐시하는 서비스 경계다. 실제 구현과 재현 명령은 [RETRIEVAL_PIPELINE](RETRIEVAL_PIPELINE.md)을 참조한다.

## Phase 4 서비스 및 UI 경계

`app.create_app(DemoService)`는 Gradio 컴포넌트/이벤트만 구성한다. UI는 trainer/optimizer를 import하거나 호출하지 않는다. `DemoService.search/select/generate/release`는 기존 `retrieve_styles`, `prepare_product`, `generate_ad`, `save_result`를 조합한다. B 모듈은 public `release_search_models()`를 추가해 기존 캐시 수명을 D에서 관리할 수 있게 한다. 원래 공개 함수 signature는 유지한다.

`DemoConfig`는 로컬 operator 경로/승인 설정, `SearchSession`은 query/Top-k/원본 파일 hash/index hash를 가진 server-side 상태다. UI 선택값은 경로가 아닌 순번이다. `DemoOutput`은 결과·ProductCanvas·원본·참조·MOCK 표시용 preview·다운로드 경로·상태 메시지를 묶는다. 실제 reference의 확대 미리보기는 별개이며 생성은 원본 reference pixels를 다시 읽는다.

검색은 CPU CLIP lazy cache, 생성은 CLIP cache 해제 후 lazy SD backend를 사용한다. 다음 검색 또는 명시적 release 때 SD를 닫는다. 모델 작업은 lock/Gradio concurrency group으로 직렬화한다. real reference 활성화는 성공한 REAL/GO smoke와 현 모델/버전의 일치를 요구하고 mock wiring은 별도 라벨로만 제공한다. [LOCAL_DEMO](LOCAL_DEMO.md)에 A/B/C/D 소유 API와 config 경계가 있다.
