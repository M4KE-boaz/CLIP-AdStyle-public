# 합성 fixture

이 디렉터리에는 작은 계약 예시만 추적한다. 실제 BG60K 이미지나 Qwen 출력이 아니다.
테스트는 pytest 임시 경로에 PNG/마스크/ZIP/메타데이터를 생성한다.

`.venv/bin/python scripts/smoke_data.py`는 `results/mock_data/` 안에 40장 합성 이미지와
대응 마스크, 메타데이터 및 `is_mock=true` manifest/caption/split을 만든다.
반복 실행 시 새 run 디렉터리를 만들며 이전 결과와 원본 자료를 덮어쓰지 않는다.
`results/mock_data/latest.json`에서 가장 최근 실행 경로와 상태를 확인한다.
실제 데이터 학습 입력은 mock을 기본 제외한다. 이 smoke에서만 `--allow-mock`을 명시한다.
