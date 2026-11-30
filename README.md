# Global AI Ethics Simulator · Team AFRICA

인공지능과 경영(2026 Fall, 강송희 교수) "문화권 기반 윤리 강화학습 3주 스프린트" 실습 저장소.
문화권 프리셋(E·S·M·I 4프레임 가중치) → 딜레마 시나리오 → ε-greedy Q-learning → Streamlit 시연.

## 구조
```
presets/_TEMPLATE.yaml   W1 프리셋 빈 양식 (복사해서 AFRICA.yaml 작성, CI 제외)
presets/AFRICA.yaml      W1 산출물 (팀이 LLM 없이 직접 작성, 아직 없음)
experiments/w1_workshop/ W1 (11주차 워크숍) 시뮬레이터 탐색·리플리케이션 실험
data/scenarios.json      W2 산출물 (AF-DP-01 홍채 · AF-SV-01 CCTV · AF-EN-01 가나 금 채굴)
docs/week2/              W2 시나리오 검토 문서
rl/agent.py              W3 학습기 (ε-greedy Q-learning, 4개 지표)
rl/reference_presets.yaml 7문화 가중치 (AFRICA=팀 확정값, 나머지=강의 예시. presets/<CODE>.yaml 우선)
rl/plot_w3.py            W3 결과 그림 (results/fig_w3_margin.png)
rl/scenario_io.py        scenarios.json 슬라이드·템플릿 형식 변환
results/                 W3 실험 결과 (runs.csv, summary.json, fig_w3_margin.png)
tests/                   재현성 테스트 (pytest)
app.py                   Streamlit 진입점 (W3 결과 4개 지표 + 가중치 직접 실험)
app_reinforce.py         교수님 원본 앱 + 팀 시나리오·가중치 연결 (인터랙티브 학습)
audit.md                 W3 감사 보고서
schemas/                 프리셋·시나리오 JSON Schema
scripts/validate.py      CI 검증 스크립트 (스키마 + Σw=1.00±0.005)
.github/                 Actions CI, PR 템플릿, Value-Check 이슈 템플릿
```

## 로컬 실행 (Python 3.11)
```bash
git clone https://github.com/gyeongjaechoe4/ai-ethics-sim-africa.git && cd ai-ethics-sim-africa
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/validate.py       # 스키마 검증
python -m rl.agent               # W3: 7문화 × 5seed(42·123·2026·7777·31337), 시나리오 AF-DP-01·AF-SV-01 → results/
pytest -q                        # 재현성 테스트 (CI와 동일)
python rl/plot_w3.py             # 결과 그림
streamlit run app.py             # http://localhost:8501
streamlit run app_reinforce.py   # 교수님 원본 기반 앱
```

## W3 실험 기준
| 항목 | 값 |
| --- | --- |
| 시나리오 | AF-DP-01 케냐 홍채 데이터, AF-SV-01 케냐 CCTV 얼굴인식 (AF-EN-01은 W2에만 포함, W3 제외) |
| AFRICA 가중치 | E 0.15 / S 0.40 / M 0.25 / I 0.20 (사하라 이남, 팀 확정값) |
| 다른 6개 문화 | 강의자료 예시 가중치 |
| 학습 | ε-greedy Q-learning(bandit), episodes 500, α 0.10, ε 1.0→0.05 decay 0.995 |
| seed | 42 · 123 · 2026 · 7777 · 31337 → 7문화 × 5seed = 35 runs |
| 지표 | Reward mean(R[400:500]), Entropy, Diversity, Pearson r, 평균 ± SD |

결과와 편향·재현성·한계 분석은 [audit.md](audit.md)에 있다.

## 협업 규칙 (7 Steps)
1. PLAN: Issue 생성 → 2. CODE: `git checkout -b feat/africa-preset` (dev에서 분기)
3. COMMIT: Conventional Commits (`feat(presets): add AFRICA draft`, `fix(rl): clamp reward to [-1,1]`, `docs(readme): ...`)
4. PUSH: `git push origin feat/...` → 5. PR: dev 대상, 템플릿·근거 링크 필수
6. REVIEW: 리뷰 승인 1건 이상 + CI 통과 → 7. MERGE: dev → main (main 병합 시 Streamlit 자동 재배포)

## 배포
Streamlit Community Cloud (https://share.streamlit.io):
1. GitHub 계정으로 로그인 → **Create app** → "Deploy a public app from GitHub"
2. Repository `gyeongjaechoe4/ai-ethics-sim-africa`, Branch `main`, Main file path `app.py`
3. **Advanced settings** → Python version **3.11** → Deploy
4. 나온 URL을 아래에 적는다. main에 머지할 때마다 자동으로 다시 배포된다.

교수님 원본 기반 앱도 보여주려면 같은 방법으로 Main file path만 `app_reinforce.py`로 바꿔 앱을 하나 더 만든다.
API 키 등 민감 정보는 코드가 아니라 Streamlit Secrets에 둔다 (현재 앱은 비밀값을 쓰지 않는다).

배포 URL: _(배포 후 기입)_

## 출처
- 강송희, "Global AI Ethics Simulator — 문화권 기반 윤리 강화학습 3주 스프린트", 인공지능과 경영 강의자료, 2026.
- Hofstede Insights, Country Comparison: https://www.hofstede-insights.com/country-comparison-tool
- World Values Survey Wave 7: https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp
- 시나리오별 출처(뉴스·판결): `data/scenarios.json`의 각 시나리오 `sources` 항목
  - AF-DP-01: Katiba Institute v Tools for Humanity 판결 보도 (The Standard, Citizen Digital, 2025)
  - AF-SV-01: 케냐 경찰 CCTV·국가 신분 DB 연동 계획 보도 (Eastleigh Voice, ID Tech, Techweez, 2026)
- Ubuntu와 AI 거버넌스: Montreal AI Ethics Institute 연구 요약 (AF-DP-01 sources)
