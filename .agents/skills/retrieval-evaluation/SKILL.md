---
name: retrieval-evaluation
description: "검색 데이터 누수, human relevance labels, Base/LoRA 대조군, P@5·nDCG@5 및 통계·보고서를 설계하거나 검증할 때 적용한다. 학습 루프 구현, 스타일 캡션 생성, 광고 이미지 생성만 수행하는 작업에는 적용하지 않는다."
---

# 광고 스타일 검색 독립 평가

## 입력과 출력

- 입력: 고정된 held-out gallery/split, Base 및 LoRA 검색 결과, 사람이 작성한 질의, 0/1/2 relevance labels, index/run provenance.
- 출력: 누수 감사, pooled annotation 자료, P@5·nDCG@5 보고서, 판단 coverage, 카테고리 편향 사례, 가능할 때 bootstrap CI와 재현 설정.
- 정확한 필드·지표 정책은 [DATA_CONTRACT](../../../docs/DATA_CONTRACT.md), 목표와 범위는 [GOALS](../../../GOALS.md), 단계는 [PLANS](../../../PLANS.md)를 읽는다.

## 절차

1. split마다 image ID, SHA, duplicate group을 검사한다. train과 평가 gallery 사이 near-duplicate group 교차가 있으면 성능 비교를 중단한다. 데모 gallery 결과로 held-out 평가를 대체하지 않는다.
2. 사람이 40~60개 영어 스타일 질의를 작성하도록 템플릿을 준비한다. Qwen 캡션을 그대로 평가 질의/정답으로 재사용하거나 CLIP cosine을 relevance 정답으로 쓰지 않는다. 사람 작성 여부와 query version을 기록한다.
3. 동일 gallery, query, tokenizer, preprocessing, 정렬 정책으로 Base와 LoRA를 비교한다. 각 index가 올바른 adapter/revision을 사용했는지 감사하고 양쪽 Top-k의 합집합으로 평가 pool을 만든다. 모델 이름과 순위를 가려 labeling 편향을 줄인다.
4. 0=무관, 1=부분 스타일 일치, 2=강한 스타일 일치의 판단 기준과 예시를 평가자에게 제공한다. 중복 `(query_id, image_id, annotator_id)`를 검사하고 disagreement 처리와 최종 grade 집계 규칙을 기록한다. 미평가 항목은 grade 0과 구분한다.
5. P@5 relevance threshold, nDCG gain/discount, IDCG 범위, unjudged 처리, 0-IDCG 및 5개 미만 결과 정책은 데이터 계약을 따른다. 구현 전에 handcrafted rankings/grades로 기대값을 손계산한다. 불완전 pool이면 그 범위의 지표임을 표시한다.
6. 학습과 무관한 동일 query set에서 per-query 지표와 macro 평균, judged coverage를 저장한다. 비교 가능한 paired queries를 기준으로 bootstrap할 때 seed·반복 수·표본 수·CI 방법을 기록한다. 표본 부족이나 라벨 부재를 수치로 꾸미지 않는다.
7. 일부 질의에서 서로 다른 제품 카테고리의 결과를 따로 검토한다. 제품 종류가 같다는 이유로 스타일 검색 성공을 판정하지 않는다. 실패 사례와 배경 스타일 일치의 근거를 보존한다.
8. 실험명, dataset/split/query/label/index hashes, checkpoint revision, config, 코드 commit을 보고서에 연결한다. 개선 주장은 동일 조건의 독립 사람 평가 결과가 있을 때만 하고 불확실성도 함께 기록한다.

## 재사용 명령

저장소 루트에서 현재 설정 검증:

```bash
.venv/bin/python scripts/validate_setup.py
.venv/bin/python -m pytest -q
git diff --check
```

아래 CLI는 구현되었고 CPU synthetic 계약을 검증했다. 실제 모델/성능 검증 상태는 [실행 안내](../../../docs/RETRIEVAL_PIPELINE.md)를 확인하고 인자를 먼저 확인한다:

```bash
.venv/bin/python scripts/make_eval_pool.py --help
.venv/bin/python scripts/evaluate_retrieval.py --help
```

## 성공 체크와 실패 처리

- 그룹 누수, duplicate queries/ratings, 미평가 grade, 빈 relevance set, 0-IDCG, ties, 5개 미만 결과, handcrafted P@5/nDCG@5를 CPU fixture로 검증한다.
- 사람 라벨 없는 경우 평가 template와 toy 지표 테스트까지만 완료할 수 있다. 실제 지표는 `BLOCKED`이며 synthetic 수치를 실제 모델 성능 표에 넣지 않는다.
- 누수 발견 시 split/index를 수정하고 영향을 받은 실험을 무효화한다. checkpoint 불일치 시 양쪽 index를 올바르게 재구축한다. missing labels는 coverage를 공개하고 추가 판정 대상으로 남긴다.
- [Prompt 3](../../../prompts/03_CLIP_LoRA_Training_and_Evaluation.txt)과 최종 [Prompt 5](../../../prompts/05_Final_Review_and_Reproducibility.txt)의 요구에 맞춰 실행 증거를 [PLANS](../../../PLANS.md)에 기록한다.

## 자원 절약

지표·누수 검증은 CPU에서 실행한다. provenance가 일치하는 검색 결과를 재사용하고 사람 평가는 중복 없는 pooled 후보부터 수행한다. 성능 비교를 위해 승인 없이 재학습하거나 평가 목적을 넘어 gallery 전체를 새로 캡셔닝하지 않는다.
