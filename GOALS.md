# 목표와 성공 판정

CLIP-Based Ad Style Retrieval and Reference-Guided Image Generation
(CLIP 기반 광고 스타일 검색 및 참조 이미지 기반 제품 광고 생성).
BOAZ 4인 팀이 4주 동안 제품 사진 1장과 스타일 문장을 받아, 유사 광고 Top-5를 찾고 선택한 광고를 참조하여 제품 외형을 보존하는 배경을 만드는 연구용 프로토타입이다.

## 필수 MVP

1. BG60K 일부를 감사하고 재현 가능한 manifest/caption/group split을 만든다. 이미지 묶음 **imgs_4 + imgs_9**, 전체 **12,658장**이 현재 사용자 지정 후보 범위다. 기존 다운로드가 있다면 그것을 우선하며 실제 수량은 감사로 확정한다.
2. frozen Qwen의 영어 배경 스타일 pseudo-caption으로 CLIP vision attention q_proj/v_proj LoRA를 실제 학습한다. text encoder와 나머지 base weights는 frozen이다.
3. adapter를 로드해 gallery를 다시 임베딩하고 NumPy cosine Top-5를 실행한다. 모델·인덱스 provenance 및 파일 경로가 일치해야 한다.
4. 사람이 만든 질의/라벨과 held-out gallery로 Base CLIP/LoRA를 공정하게 비교한다. 학습 완료와 검색 품질 개선은 별도 판정한다. 개선이 없어도 실제 결과를 보고한다.
5. 팀원이 같은 config/seed/환경 기록으로 CPU 검증과 허가된 GPU 실험을 재현할 수 있다.

## 추가 기능 및 독립 위험

rembg → SD1.5 Inpainting → 실제 참조 이미지 IP-Adapter → 원본 제품 재합성. 생성은 조기 smoke를 통과해야 통합한다. 제품 픽셀 보존과 배경의 스타일·자연스러움은 별도 평가한다. 한국어 질의는 번역 경로 검증 이후 확장하며, 초기 검색·캡션은 영어 기준이다.

## 비목표

전체 BG60K 처리, Vector DB/FAISS 서비스 구축, Qwen·SD·IP-Adapter fine-tuning, 임의 SDXL 전환, 생성 품질 보장, 상용 배포, 미측정 VRAM/속도/개선율 약속은 범위 밖이다.

## 완료 판정

| 항목 | 필요한 증거 | 현재 상태 |
|---|---|---|
| Setup | 문서/4 Skills/계약/경로 테스트와 발견 기록 | 검증 근거는 SETUP_VERIFICATION(문서 삭제됨 · git 기록 참조) |
| 데이터 | 실제 ZIP 감사, 검수 보고서, 누수 없는 split | CPU_MOCK 구현/40장 smoke 통과; 실물 BLOCKED |
| 검색 MVP | 실제 adapter/checkpoint, 재색인, 실행 로그 | CPU_MOCK 구현/20장 E2E 통과; pretrained CLIP 학습 NOT_RUN |
| 스타일 개선 주장 | human labels, 동일 조건 비교, 불확실성/편향 보고 | BLOCKED; 라벨·실험 없음 |
| 로컬 UI | Upload→Search→Select→Generate→Composite→Save 및 상태 표시 | CPU_MOCK/실제 rembg/브라우저 PASS; real 모델은 BLOCKED |
| 참조 생성 | 승인된 환경의 실제 smoke 및 제품 보존 검사 | CPU rembg/mock 및 제품 보존 PASS; 실제 SD/IP NOT_TESTED |

일정·Go/No-Go·담당과 우회 경로는 [PLANS](PLANS.md), 예산은 [COST_AND_RISKS](docs/COST_AND_RISKS.md)를 따른다.
