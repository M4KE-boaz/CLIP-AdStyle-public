# GPU 피드백 검증 — 2026-11-17

- GPU: NVIDIA RTX PRO 5000 72GB Blackwell, torch 2.15.0+cu132.
- 업로드 준비 시점 로컬 HEAD: bed1b1b61a7d50693d49a1f6955319cd0d15f08e + 미커밋 피드백 변경. 실행 소스 SHA는 [측정 기록](metrics.json) 참조.
- 기존 서버 작업트리 수정 없이 별도 `~/workspaces/clip-adstyle-gpu-feedback-20261117` 폴더에서 실행. 기존 모델 재사용, 다운로드 없음.
- 입력: org/add/evaluation-metrics의 화장품/가방/밥솥/부츠/텀블러 5개. 최초 피드백의 타일/운동화/시계/화장품/선글라스 원본 입력은 확보하지 못했으므로 동일 샘플 재현은 아님.
- text_only 5제품 × 4조건 = **20/20 REAL/GO**, 별도 초기 smoke 2장 포함 총22장. seed42, 512×512, fp16, steps20.
- 열 순서: stage0 기존(.65, center_y .5), stage1 배치(.55, .58), stage2 프롬프트 보강 추가, stage3 feather1.5 추가. 모든 조건에서 center_x .5.
- 20장 추론 시간(모델 로딩 제외): 평균 1.138초, 범위 1.113~1.531초. 첫 호출의 모델 로드 포함 wall 시간은 각 metadata 별도 기록.
- peak torch allocated VRAM: 3248.6 MiB. 프로세스 전체 VRAM 및 다른 프로세스 점유와 구분해야 함.
- 불투명 제품 픽셀 최대 차이: 0 (20장 모두). 입력 알파를 사용했으므로 rembg 모델 품질 비교는 NOT_RUN.
- reference/IP-Adapter 및 adapter3×3: **BLOCKED**. 시작 여유 약4.3GB, 안전 여유를 뺀 할당 한도 약3.8GB로 제한. 기존 reference 측정치 약4.5GB와 추가 여유를 충족하지 못함. 다른 프로젝트 vLLM은 유지. reference 생성 자체를 시도하거나 성공한 것으로 집계하지 않음.
- 서버 suite: 최초 배포 fixture 부재로 실패, 보완 후143 passed/1 failed; 마지막 경로 보호 테스트는 외부 indexes 심볼릭 링크가 원인. 로컬 indexes 디렉터리로 분리 후 해당 테스트1 passed. setup PASS. 최초/중간/최종 상세 로그는 로컬 results/gpu-feedback-20261117에 보존. 이는 GPU 환경의 단위 테스트이며 전체 테스트가 GPU 연산인 것은 아님.
- GPU 생성 프로세스 종료 확인, 기존 vLLM 프로세스만 잔존.

## 육안 검토

비교 격자(공개 저장소에는 미포함)의 행은 cosmetic/bag/cooker/boots/tumbler, 열은 stage0~3.
화장품 stage3은 표면/받침이 나타나 접지가 개선된 예가 있으나, 가방 stage3은 떠 보인다.
부츠의 바닥 질감/접지 문제도 남는다. 밥솥 주변 소품과 일부 바닥/벽 질감이 조건에 따라 크게 달라진다.
단일 seed와5개 대체 입력의 관찰이며 통계적 화질 개선/최적 조합을 주장하지 않는다.
프롬프트 보강은 접지 그림자를 보장하지 않으며, 별도의 그림자 합성/참조 물체 제거는 여전히 후속 작업이다.

## 공유 산출물

공유용 측정 기록은 [metrics.json](metrics.json), 실제 GPU 실행 소스는 [gpu_ablation_run.py](gpu_ablation_run.py)이다. 실행 소스는 기존 서버 경로를 사용하는 실험 기록이며 일반 사용자용 실행은 상위 문서의 API CLI를 사용한다.
