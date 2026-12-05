# 다음 작업 재호출

현재 저장소에서 아래 단계 **하나만** 실행한다. 자세한 요구는 원본 프롬프트에 있으며, 최신 계약/상태는 [AGENTS](AGENTS.md), [PLANS](PLANS.md), [DATA_CONTRACT](docs/DATA_CONTRACT.md)를 우선 비교한다. 충돌은 조용히 덮지 말고 결정 로그로 남긴다. 이전 단계 완료는 GPU/다운로드 승인으로 해석하지 않는다.

1. **데이터**: “`prompts/01_BG60K_Data_Pipeline.txt`를 읽고 `$bg60k-data-pipeline`으로 Phase 1만 구현해. 실물 파일이 없으면 CPU 합성 fixture로 진행하고 실제 BG60K/Qwen은 BLOCKED로 남겨. 대형 다운로드/GPU 실행 금지.”
2. **생성 조기 검증**: “`prompts/02_SD_IPAdapter_Early_Smoke.txt`와 `$reference-ad-generation`으로 Phase 2의 CPU mask/composite/mock smoke를 구현해. 실모델 경로는 허가와 호환성 확인 전 NOT_TESTED로 둬.”
3. **학습·검색·평가**: “`prompts/03_CLIP_LoRA_Training_and_Evaluation.txt`를 `$clip-lora-retrieval`, `$retrieval-evaluation`로 구현해. CPU 합성 테스트만 실행하고 실제 학습/성능 주장은 보류해.”
4. **통합**: “`prompts/04_Gradio_Integration.txt`를 읽고 계약을 유지하며 Phase 4만 연결해. 검색과 생성 버튼을 분리하고 REAL/CPU_MOCK/BLOCKED를 표시해.”
5. **리뷰**: “`prompts/05_Final_Review_and_Reproducibility.txt`로 독립 검증해. 실제 근거를 확인하고 결함만 수정하며 미실행 항목을 명시해.”

Prompt 1 준비물: 이 저장소와 개발 venv, 선택적으로 사용 허가된 이미지 ZIP 2개·대응 mask ZIP·`bg60k_info.txt`의 로컬 경로. 없으면 합성 fixture 경로로 시작할 수 있다. 실제 ZIP 포맷/극성/라이선스/수량은 아직 미검증이다.
