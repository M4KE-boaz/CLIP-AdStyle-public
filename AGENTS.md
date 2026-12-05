# 저장소 개발 규칙

- 현재 저장소에서 작업한다. 원본 `prompts/`와 기존 자료를 보존하며, 요청 없이 저장소 생성·이동·Git reset/clean/push를 하지 않는다.
- [GOALS.md](GOALS.md)는 범위, [PLANS.md](PLANS.md)는 실행·검증 상태의 기준이다. 복잡한 작업은 해당 Phase의 선행 조건·진행·근거를 갱신한다.
- Mac M1은 CPU 계약/fixture 테스트가 기본이다. MPS와 Linux NVIDIA CUDA의 지원 여부는 각각 검증한다. GPU 임대·유료 API·대용량 데이터/모델 다운로드·외부 업로드는 명시적으로 승인된 범위만 실행한다. 한 단계 승인은 다음 대규모 실행의 승인이 아니다.
- `REAL`, `CPU_MOCK`, `NOT_RUN`, `BLOCKED`를 구분한다. 합성 자료는 `is_mock=true`; 실제 학습 입력에 기본 제외한다. 실행하지 않은 학습·생성·성능 향상을 주장하지 않는다.
- A: data/caption, B: clip/search/evaluation, C: generation, D: app/utils/통합 검증. 모듈 API는 [ARCHITECTURE](docs/ARCHITECTURE.md), 파일 계약은 [DATA_CONTRACT](docs/DATA_CONTRACT.md)를 따른다. 계약 변경 시 문서·설정·호출자·테스트를 함께 수정한다. 위임 시 파일 소유권을 나눈다.
- 작업에 맞는 `.agents/skills/*/SKILL.md`만 읽는다. CLIP vision attention q_proj/v_proj LoRA 외 모델은 frozen. 검색 벡터를 IP-Adapter 입력으로 넘기지 않는다.
- 핵심 계약/버그는 실패 테스트 → 최소 수정 → 관련 테스트 순서로 검증한다. 기본 확인: `.venv/bin/python -m pytest -q`, `.venv/bin/python scripts/validate_setup.py`, `git diff --check`. 현재 setup 테스트는 모델 동작을 검증하지 않는다.
- seed, config, Git 상태, 데이터/split 해시, 모델 revision, adapter 해시, 환경, 실행 시간·비용을 기록한다. 대용량 산출물/비밀은 Git에서 제외하고 작은 합성 fixture만 추적한다.
- 같은 duplicate group은 split을 넘지 않는다. 비교는 동일 held-out gallery와 사람이 만든 질의/라벨로 수행한다. Qwen pseudo-label/CLIP 점수는 평가 정답이 아니다.
- 실패·미검증·차단 사유와 실제 명령/출력을 남긴다. 중요한 설계 변경은 [DECISIONS](docs/DECISIONS.md)에 이유·근거를 기록한다.
