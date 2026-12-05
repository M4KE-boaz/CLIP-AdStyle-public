# 데모 켜기 / 끄기

**기본 상태는 "모두 꺼짐"이다.** 데모 앱은 모델을 메모리에 올린 채 계속 떠 있으므로, 쓰고 나면 반드시 끄고 꺼진 것을 확인한다.

| 실행 위치 | 되는 기능 | RAM | GPU 메모리 |
|---|---|---|---|
| Mac (CPU) | 검색, 배경 제거 (생성 X) | 약 1.1GB, 한국어 번역 켜면 +약 9GB | 없음 |
| GPU 서버 | 검색, 배경 제거, 생성(text-only/reference), 한국어 번역 | 수 GB | 생성 3~4.5GB, 번역 켜면 +약 9GB |

모델은 처음 쓰는 순간 올라가고 **앱을 끌 때까지 내려가지 않는다.** 앱을 켜둔 채 잠시 비우려면 화면 하단 **"로드된 모델 메모리 해제"** 버튼을 누른다.

## Mac에서 (GPU 없이)

준비물은 [CPU_DEMO](CPU_DEMO.md) 참고. 저장소 루트에서:

```bash
# 켜기 (이 터미널을 열어둔 채 사용)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python app.py --config configs/demo-cpu-pilot.json
# 학습 버전별 비교(원본·10k·20k·40k·60k)는 대신:
# HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python app.py --config configs/demo-versions-cpu.json
# → 브라우저 http://127.0.0.1:7860

# 끄기: 켠 터미널에서 Ctrl+C. 터미널을 닫았거나 확실히 하려면
lsof -ti tcp:7860 | xargs kill
# 확인: "꺼짐"이 나와야 함
lsof -i tcp:7860 || echo "꺼짐"
```

## GPU 서버에서 (생성까지)

서버: `<user>@<GPU_HOST>`(접속 정보는 팀 내부에서 공유), 작업 경로 `~/workspaces/clip-adstyle-train`.

```bash
# 1) Mac에서 접속 + 포트 연결 (이 창을 열어둔 채 사용)
ssh -L 7860:127.0.0.1:7860 <user>@<GPU_HOST>

# 2) 서버에서 켜기 (기존 앱이 있으면 내리고 다시 띄움, 백그라운드 실행)
~/workspaces/clip-adstyle-train/results/clip-pilot-20261112/restart_app.sh --gpu-approved
# → Mac 브라우저 http://127.0.0.1:7860

# 3) 끄기 (같은 SSH 창에서)
pkill -f "bin/python app.py --config"

# 4) 확인
pgrep -af "bin/python app.py" || echo "앱 꺼짐"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv   # 0 MiB 근처
ss -ltn | grep ":7860 " || echo "포트 닫힘"

# 5) SSH 종료 (포트 연결도 끊김)
exit
```

**주의:** `restart_app.sh`는 앱을 SSH와 분리해 띄운다. **SSH만 닫으면 서버 앱은 계속 GPU/RAM을 점유한다.** 반드시 3~4단계를 거친 뒤 나온다.

서버 설정 파일: `results/clip-pilot-20261112/demo-lora126.json` (검색 + 번역 + 생성 전체). 서버 인스턴스 자체(Alibaba ECS)는 다른 프로젝트도 쓰므로 이 절차로 끄지 않는다. 비용 때문에 인스턴스를 멈춰야 하면 클라우드 콘솔에서 한다.

## 끄기 체크리스트

- [ ] Mac: `lsof -i tcp:7860` 결과 없음
- [ ] 서버: `pgrep -af "bin/python app.py"` 결과 없음
- [ ] 서버: `nvidia-smi` 메모리 0 MiB 근처 (다른 프로젝트가 쓰는 중이면 그만큼은 남음)
- [ ] SSH 창 종료
