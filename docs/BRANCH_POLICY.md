# 브랜치 정책 — `exp/demo-ko-generation` (해제됨)

**2026-11-17 프로젝트 소유자 결정으로 main merge 금지 규칙을 해제했다.** 데모·번역·생성·웹 API 작업은 일반 기능 브랜치처럼 PR로 main에 합친다(ADR-030).

## 이력

- 2026-11-12: 한국어 질의 번역, 실제 SD1.5/IP-Adapter 생성 데모, CPU 데모 문서를 `exp/demo-ko-generation`으로 분리하고 main merge를 금지했다. 사유는 main 계약(English-only 질의 정책 등)을 팀 합의 없이 바꾸지 않기 위해서였다.
- 2026-11-17: 금지를 해제했다. 이 브랜치와 `exp/clip-full-train`, `docs/evaluation-summary`를 main으로 PR한다.

## main에 들어가면서 바뀌는 계약

- 질의 언어: 기본은 여전히 English only. demo config에 `translation_model/revision`이 있을 때만 한국어를 로컬 Qwen으로 번역해 받는다(ADR-022).
- 실제 생성: `--gpu-approved`와 CUDA가 있을 때만 켜진다. 번역·생성 품질의 사람 평가는 아직 없다.
