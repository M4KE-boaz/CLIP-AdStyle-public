---
name: clip-lora-retrieval
description: "CLIP frozen text와 vision attention LoRA, contrastive 학습, gallery 임베딩 및 NumPy 검색을 구현하거나 검토할 때 적용한다. BG60K 캡션 제작, SD 생성 또는 독립적인 사람 검색 평가만 하는 작업에는 적용하지 않는다."
---

# CLIP LoRA와 검색

## 입력과 출력

- 입력: 검증된 manifest/captions/splits, `openai/clip-vit-base-patch32`와 processor revision, 학습·검색 설정.
- 출력: LoRA adapter와 학습 로그, 정규화 float32 `embeddings.npy`, 순서가 일치하는 `image_ids.json`, `index_meta.json`, Top-k 검색 결과.
- [DATA_CONTRACT](../../../docs/DATA_CONTRACT.md)의 join/index 계약, [ARCHITECTURE](../../../docs/ARCHITECTURE.md)의 학습·추론 분리와 [PLANS](../../../PLANS.md)의 단계 범위를 따른다.

## 절차

1. 이미지/캡션/split을 ID로 조인하고 실제 학습에서 mock·제외 상태·누락 파일을 거절한다. train/val/test 중복 그룹 교차를 먼저 검사한다. 영어 스타일 캡션이 기본이며 한국어 동등 성능을 가정하지 않는다.
2. 모델 객체의 vision attention 내부 모듈명을 탐색한다. vision의 `q_proj`, `v_proj`만 정확히 식별해 LoRA를 적용한다. text attention까지 잡는 suffix-only 전체 모델 타기팅을 피한다. 대상이 없거나 trainable 수가 0이면 즉시 실패시킨다.
3. CLIP text encoder와 원본 base weights를 동결한다. 허용된 vision LoRA 외 projection/logit_scale 등도 업데이트하지 않는다. trainable 이름·개수·gradient와 optimizer 대상 목록을 기록한다.
4. 동일 CLIP 공간의 image/text projected embedding을 L2 정규화한다. 기대 차원 512와 tokenizer 길이 77은 실제 checkpoint에서 확인하고 잘림을 기록한다. 0 norm, NaN, 차원 불일치를 거절한다.
5. image↔text 대칭 InfoNCE를 기준으로 만들고 shape/positive index를 손계산 fixture로 검증한다. 반복 캡션·유사 스타일의 false negative를 조사한다. ambiguous-negative masking/multi-positive는 근거와 별도 설정으로 관리하며 유사 캡션을 무조건 정답 관계로 만들지 않는다.
6. CPU 합성 12~24장과 작은 mock 모델로 한 optimizer step을 검증한다. LoRA 변화, frozen text/base 불변, 유한 gradient/loss를 확인한다. 이 테스트는 실제 checkpoint 학습이나 스타일 향상 증거가 아니다.
7. 승인된 GPU와 실제 valid 데이터가 갖춰진 뒤에만 1.5K~3K 파일럿을 실행한다. seed, precision, accumulation, early stop, checkpoint/resume와 revision을 기록한다. 파일럿이 끝났다고 전체 학습을 자동 시작하지 않는다.
8. 학습 adapter를 vision encoder에 다시 로드한 뒤 해당 gallery 전체 임베딩을 새로 계산한다. 행과 ID의 순서·개수, checksum, 모델/adapter/processor revision, gallery split을 검증한다. 이전 base index와 새 adapter를 섞지 않는다.
9. frozen text query embedding과 정규화 gallery의 NumPy 내적으로 Top-5를 구한다. 동점은 계약의 결정적 정렬 규칙을 따른다. 빈/과도한 길이 질의, 누락 이미지, 호환되지 않는 index는 명시적 오류다. Vector DB/서버/FAISS를 도입하지 않는다.

## 재사용 명령

저장소 루트에서 현재 설정 검증:

```bash
.venv/bin/python scripts/validate_setup.py
.venv/bin/python -m pytest -q
git diff --check
```

아래 CLI는 구현되었고 CPU synthetic 계약을 검증했다. 실제 모델/성능 검증 상태는 [실행 안내](../../../docs/RETRIEVAL_PIPELINE.md)를 확인하고 인자를 먼저 확인한다:

```bash
.venv/bin/python scripts/train_clip_lora.py --help
.venv/bin/python scripts/build_gallery.py --help
.venv/bin/python scripts/search_styles.py --help
```

## 성공 체크와 실패 처리

- 대상 발견 실패, text/base 동결, optimizer 한 step, empty batch/repeated captions/multi-positive 경계, embedding norm, 4-vector cosine 순위, index 행 순서·revision 불일치의 CPU 테스트가 통과해야 한다.
- 학습 완료는 실제 학습 로그와 adapter가 있을 때만 기록한다. 검색 개선은 동일 held-out gallery와 사람 라벨의 독립 평가가 있어야 주장한다. 평가 설계는 [retrieval-evaluation](../retrieval-evaluation/SKILL.md)에 위임한다.
- OOM은 batch/accumulation/precision 설정을 기록하며 조정하고 무한 재시도하지 않는다. target 오류는 코드·모델 구조를 수정하며 silent no-op이나 text LoRA로 우회하지 않는다. 호환되지 않는 index는 재생성 대상으로 표시한다.
- 실행 증거와 남은 제약을 [PLANS](../../../PLANS.md)에 남긴다. 상세 범위는 [Prompt 3](../../../prompts/03_CLIP_LoRA_Training_and_Evaluation.txt)을 읽는다.

## 자원 절약

CPU 계약 테스트를 우선하고 GPU에서 Qwen·SD와 CLIP을 동시에 상주시켜 메모리를 낭비하지 않는다. index는 provenance가 완전히 같을 때만 재사용한다. 평가 gallery와 시연 gallery를 구분하며 대량 학습·다운로드에는 해당 사용자 승인이 필요하다.
