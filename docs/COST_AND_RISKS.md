# 비용과 기술 위험

총 프로젝트 상한 **150,000원**, GPU 임대 목표 상한 **75,000원**. 나머지는 저장 공간/예비비다. 현재 GPU 비용·시간·VRAM은 미측정이며 요금이나 완료 시간을 보장하지 않는다. 현재 단계 GPU/유료 API 사용 없음.

## 비용 통제

실행 전 작업자·승인 범위·인스턴스·시간당 요금(통화/환율/세금/저장 비용 포함)·남은 예산·자동 종료 방법을 기록한다. 사용 가능 시간은 `(승인 예산 - 누적 비용 - 저장/예비비) / 실제 시간당 요금`으로 계산한다. 모델 다운로드/idle 시간도 청구 시간을 포함한다. GPU 작업 뒤 인스턴스 종료와 청구 상태를 확인한다.

이후 `results/gpu_usage.csv` 필드: run_id, operator, approval_reference, provider, gpu, start_utc, end_utc, billed_hours, hourly_rate, currency, fx_krw, storage_krw, total_krw, peak_vram_mb, outcome. 실행하지 않은 행은 만들지 않는다. 비용 상한 도달 예상이면 새 실행을 중단하고 축소 범위를 정한다.

| 위험 | Go 조건 | No-Go / 우회 |
|---|---|---|
| 데이터 접근/라이선스/손상 | 실제 권한·ZIP 감사·해제 공간 확인 | CPU 합성 fixture만; 실물 BLOCKED |
| 마스크 극성/참조 제품 누출 | 오버레이 검수 및 명시적 polarity | full-image 기본, 배경 전처리 보류 |
| Qwen 호환성/VRAM | local revision 및 승인된 50~100장 pilot | mock 파이프라인, 실캡션 BLOCKED |
| noisy labels/false negatives | 사람 QC, loss 옵션별 대조 | 개선 주장 보류, 데이터 보정 |
| LoRA 무효/동결 실패 | vision q/v 실제 target·gradient audit | 학습 중단, 모델 구조 확인 |
| SD/IP-Adapter 충돌/OOM | 실제 호환 weight와 1회 smoke | 명시적 text-only 또는 검색 전용 |
| 누수/평가 편향 | held-out 그룹·human queries/labels | 비교 중단, split/index 재구축 |
| 통합/기간 | 모듈 API와 CPU E2E | 생성 범위 축소, 검색 MVP 우선 |

생성 smoke 판정은 GO / NO-GO / NOT_TESTED. CPU mock 통과는 실모델 GO가 아니다. 재시도는 오류 원인·횟수·비용을 기록하고 무한 반복하지 않는다. 라이선스/가중치/실데이터/GPU 승인이 없는 현재 실모델 경로는 NOT_TESTED다.

Phase 3 CPU_MOCK 실측: 20장 tiny random CLIP/PEFT E2E 본체 0.323초(패키지 import 제외), process peak RSS 347.5 MiB, 유료 비용0. 실제 ViT-B/32 pretrained 학습 시간/VRAM은 미측정이다. 24GB NVIDIA pilot은 batch16/accum2/fp16부터 검토하되 충분하다고 보장하지 않는다. gradient accumulation은 contrastive negative pool을 키우지 않으며, OOM 시 config/오류를 기록하고 종료한다. CUDA 실행 시 allocated peak VRAM을 기록한다. 세부 정책은 [RETRIEVAL_PIPELINE](RETRIEVAL_PIPELINE.md).
