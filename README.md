# code_v3_sarima — SARIMA + 개입분석 기반 SCM Agent

## 프로젝트 정체성

`code_v2` 의 Plan-and-Execute 프레임워크를 상속하되 **수요 예측 방법론을 근본부터 다시 설계** 한 독립 프로젝트입니다.

| 측면 | code_v2 (v3phase/M4) | **code_v3_sarima (본 저장소)** |
|---|---|---|
| 수요 예측 기본 모델 | ARIMA (`seasonal=False`) | **SARIMA** (`seasonal=True, m=12`) |
| 학습 윈도우 기본 | 36개월 | **120개월** (10 seasonal cycles) |
| 특이치 처리 | 무처리 (36개월 cutoff 로 간접 회피) | **개입분석** (Box & Tiao 1975) — COVID 기간을 SARIMAX 외생변수 더미로 명시 |
| 방법론 문서 | 없음 | [`METHODOLOGY.md`](METHODOLOGY.md) 정식 문서화 |
| 저장소 | `Junghwamin/SCM_Agent` | 별도 원격 저장소 |

이 분리는 의도적입니다 — `code_v2` 는 논문 심사 baseline 으로 보존하고, 본 프로젝트는 **개선 방법론을 자유롭게 실험** 하면서 논문 §3.2 의 새 기여로 편입 시키는 것을 목표로 합니다.

## 빠른 시작

```bash
# 1) 가상환경 + 의존성
python -m venv .venv
.venv\Scripts\activate           # Windows
# source .venv/bin/activate      # Linux/Mac
pip install -r requirements.txt

# 2) .env 설정
cp .env.example .env
# .env 파일 열어 ANTHROPIC_API_KEY 채우기

# 3) 실행 (PowerShell)
.\scm.ps1                                   # Phase 1 탐색 진입
.\scm.ps1 "C22 2026년 7월 최소 생산량"     # Phase 2 직행

# 3'') 실행 (bash)
chmod +x scm.sh
./scm.sh
```

## 3-Phase 대화 모델 (code_v2 로부터 상속)

| Phase | 역할 | 허용 tool |
|---|---|---|
| **1 탐색** | 무슨 도구가 있는지 안내 (데이터 I/O 0) | `capability_list`, `capability_describe` |
| **2 실행** | Planner → Validator → Executor → Synthesizer | (Layer 2 함수 5개) |
| **3 해석** | 방금 결과 해석·인용 (read-only) | `plan_log_read` |

`/scm agent <질의>` 로 Phase 1 → 2 승급, `/menu` 로 Phase 3 → 1 복귀.

## 방법론 핵심 — 왜 SARIMA + 개입분석인가

전체 상세: [`METHODOLOGY.md`](METHODOLOGY.md)

간단 요약:

1. **SARIMA(p,d,q)(P,D,Q)₁₂ 가 옳은 이름값**: 기존 `arima` 는 `seasonal=False` 로 하드코딩돼 계절성을 전혀 학습하지 않음. KOSIS 월별 출하지수에 존재하는 연간 계절 패턴(설·추석·휴가·연말 재고 조정)을 포착하려면 seasonal=True, m=12 필수.

2. **120개월 = 10 seasonal cycles**: Prophet 공식 가이드는 연간 계절성 학습에 최소 2 사이클 요구하지만 안정적 추정엔 10+ 권장. 36개월(3 사이클)은 경계선이라 계절성 추정이 노이즈에 취약.

3. **특이치는 제거가 아니라 표식**: 2020-03~2021-06 COVID shock 을 "36개월만 쓰기로 잘라내기" 로 회피하는 것은 **정보 폐기**. Box & Tiao (1975) 이래 표준 기법인 **개입분석(intervention analysis)** 은 해당 기간을 외생 더미 변수로 명시 주입 → 모델이 "알려진 외생 충격" 과 "일반 추세·계절성" 을 분리 학습 → 미래 예측 시 shock 만 자연스럽게 제외.

## 저장소 구조

```
code_v3_sarima/
├── README.md                       ← 본 문서
├── METHODOLOGY.md                  ← ⭐ 방법론 정식 문서 (논문 §3.2 편입 대상)
├── requirements.txt
├── .env.example
├── scm.ps1 / scm.sh                ← 3-Phase 런처
│
├── src/
│   ├── schemas.py                  ← Pydantic 입출력 계약 (SARIMA 필드 포함)
│   ├── paths.py                    ← 단일 루트 경로 관리
│   ├── functions/                  ← Layer 2: 5개 순수 함수
│   │   ├── f_demand.py             ← ⭐ SARIMA + intervention + winsorize
│   │   ├── f_production_trend.py
│   │   ├── f_capacity.py
│   │   ├── f_min_production.py
│   │   └── f_report.py
│   ├── agent/                      ← Layer 3: Plan-and-Execute
│   │   ├── planner.py
│   │   ├── validator.py
│   │   ├── executor.py
│   │   ├── synthesizer.py
│   │   ├── synonyms.py
│   │   └── prompts/
│   │       ├── planner_system.md
│   │       └── planner_few_shot.json
│   └── cli/                        ← Layer 4: 3-Phase interactive
│       └── main.py
│
├── agent_v2/                       ← Phase 1/3 대화 에이전트 (격리 보장)
│   ├── src/
│   │   ├── orchestrator.py
│   │   ├── config.py
│   │   ├── cli.py
│   │   ├── tools/
│   │   │   ├── base.py
│   │   │   ├── registry.py         ← mode="phase1"|"phase3" 화이트리스트
│   │   │   ├── capability.py       ← 메타데이터 (Phase 1)
│   │   │   └── plan_log_read.py    ← 실행 로그 (Phase 3)
│   │   └── ui/
│   │       └── tui.py
│   └── data/
│       ├── memory/                 ← 추후 Phase 4 에서 활성화
│       └── knowledge_index/        ← 추후 RAG 용
│
├── data/
│   ├── raw/
│   │   ├── kosis/                  ← KOSIS 출하·생산지수 (122개월)
│   │   └── kamp/                   ← KAMP 사출성형기 (gitignored, 로컬 only)
│   ├── processed/
│   │   └── kamp_capacity_params.json
│   └── interim/
│
├── scripts/
│   ├── backtest.py                 ← walk-forward 평가 (--experiment-tag 지원)
│   └── extract_kamp_capacity.py    ← KAMP 원본 → JSON 파생
│
├── tests/
│   ├── test_f_min_production.py
│   ├── test_f_demand_sarima.py     ← ⭐ SARIMA + intervention 회귀 방지
│   ├── test_registry_mode.py
│   ├── test_capability_tools.py
│   └── test_planner_safety_net.py
│
├── logs/
│   └── plans/                      ← Executor 감사 로그
│
└── paper_v2/                       ← 논문 문서 (방법론·평가 요약)
```

## 격리 원칙 (code_v2 계승)

1. **`src/` 와 `agent_v2/` 는 import 관계 없음** (agent_v2 의 `capability.py` 만 메타데이터 inspect 목적의 지연 import 허용).
2. **Phase 별 tool 화이트리스트** 로 2중 방어 — 등록되지 않은 tool 은 Anthropic API 호출 시점에 스키마 자체가 전달되지 않아 구조적 격리.
3. **경로 화이트리스트** `agent_v2/src/config.py::ALLOWED_READ_PATHS` 로 파일 접근 제한.

## 상태

| 마일스톤 | 상태 | 내용 |
|---|---|---|
| M0 | ✅ | 프로젝트 뼈대, data 복사, git init |
| M1 | 진행 중 | Layer 2 5개 함수 (SARIMA + intervention 중심) |
| M2 | 대기 | Agent layer (Plan-and-Execute) |
| M3 | 대기 | 3-Phase CLI + agent_v2 |
| M4 | 대기 | backtest (baseline vs intervention 비교) |
| M5 | 대기 | 방법론 문서 완성 + 논문 §3.2 편입 초안 |

## 라이선스 / 인용

학술 연구용. 인용 시 방법론 문서 `METHODOLOGY.md` 참조.
