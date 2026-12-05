# 11/17 생성 피드백 반영

## 화면에서 비교

Front의 세부 설정에서 `기존 설정`과 `개선 후보 설정`을 전환한다.
후보: adapter=0.45, product=0.55, center=(0.5,0.58), feather=1.5,
프롬프트 보강 켬, steps=20, seed=42. 이는 최적 조합이나 화질 개선이 입증된 값이 아니다.
기존 설정 버튼은 adapter=0.6, product=0.65, center=(0.5,0.5), feather=0,
보강 끔으로 복원한다. 제품/질의/선택 참조는 유지한다.

보강은 검색 뒤 생성 프롬프트에만 적용한다. 품질·표면 접지·그림자·자연광 문구와
negative 문구를 추가한다. 기존 API 호출은 기본적으로 보강 끔/feather=0이다.
`metadata.json`에 source_prompt, prompt, options.enhance_prompt,
실제 negative_prompt, placement.feather_radius를 저장한다.
합성 그림자를 새로 그리거나 참조 속 제품을 제거하는 구현은 포함하지 않는다.
feather는 기존 반투명 alpha 경계에만 적용되며 불투명 제품 내부는 보존한다.

## 3×3 격자

JSON 파일은 아래처럼 준비한다. product는 JSON 파일 기준 상대 경로이며,
selected는 검색 Top-5의 0부터 시작하는 선택 번호다.

```json
[
  {"name":"shoe", "product":"shoe.png", "query":"natural outdoor stone surface", "selected":0}
]
```

먼저 실행 계획만 만든다. 각 실행은 새 output 경로를 사용한다.

```bash
.venv/bin/python scripts/sweep_generation_api.py --cases cases.json --output results/sweep-plan
# 준비된 서버에서 실제 9장/제품 생성. GPU 실행은 승인된 환경/범위에서 수행한다.
.venv/bin/python scripts/sweep_generation_api.py --cases cases.json --output results/sweep-real --execute
```

adapter 0.3/0.45/0.6 × product 0.45/0.55/0.65, center_y=.58,
seed=42, steps=20 고정. 케이스별로 한 번만 검색해 같은 참조를 쓴다.
행은 adapter, 열은 product 순서. 실제 선택 참조 ID/픽셀 해시는 response.json에서 확인한다.
`--enhance-prompt`, `--feather-radius 1.5`, `--mode text_only`로 비교한다.
별도 실행끼리는 같은 검색 모델/인덱스와 입력을 유지해야 한다.
실패 시 즉시 중단하며 완료된 셀/응답은 보존한다. mock 결과에는 CPU_MOCK 라벨이 붙는다.

## 검증 및 남은 실험

CPU: 전체 pytest 143 passed / 1 skipped, setup PASS, JS syntax/diff 검사 PASS.
mock HTTP 서버를 통한 9셀 실행과 격자 저장 PASS. 이후 기존 가중치를 사용한 실제 GPU 생성22장 검증 완료(아래 참조).
브라우저 접근 호스트 부재로 화면 렌더링과 클릭 시연 NOT_TESTED.

reference 화질, 모델별 rembg 비교, 접지 그림자 합성, BG60K 제품 제거 참조,
자동 생성 평가/시간·메모리/사람 평가 자료 통합은 후속 범위다.
`org/add/evaluation-metrics`는 앱 파일을 포함하지 않는 별도 트리이므로 통째로 병합하지 않았다.

## GPU 실행 후속 (11/17)

실제 text-only22장 생성 및 제품 보존 검증 완료. 대체제품5개×4단계 비교20장,
별도초기2장이며 원본 피드백5샘플의 동일 조건 재현은 아니다.
결과와 제한은 [GPU 검증 보고서](generation-feedback/GPU_VERIFICATION.md),
측정값은 [metrics.json](generation-feedback/metrics.json)에 있다.
전체 이미지와 상세 로그는 로컬 `results/gpu-feedback-20261117/`에 보존한다.
현재 서버의 다른 프로젝트 메모리 점유 때문에 reference/adapter3×3는 BLOCKED.
