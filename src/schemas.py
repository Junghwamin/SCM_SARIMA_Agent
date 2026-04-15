"""
src/schemas.py — Pydantic 입출력 스키마 공유 모듈 (code_v3_sarima)

[code_v2 대비 변경점]
    - DemandInput.lookback_months 기본값 36 → 120 (10 seasonal cycles 확보)
    - DemandInput.model enum 에 "sarima" 추가, 기본값 "arima" → "sarima"
    - DemandInput 에 intervention 관련 3개 필드 신규
        · handle_outliers : "none" | "winsorize" | "intervention"  (기본 "intervention")
        · intervention_start / intervention_end : COVID 개입 창 (기본 2020-03 ~ 2021-06)
    - DemandOutput 에 intervention 적용 여부 + β 계수 필드 신규 (투명성)

[설계 원칙]
    1. 모든 입출력은 Pydantic BaseModel 로 선언 — 런타임 검증 내장
    2. Field(...)에 constraint 를 명시 — 잘못된 입력은 함수 본체에 도달 못 함
    3. Literal 타입으로 enum 효과 — 오타 방지
    4. 기본값은 METHODOLOGY.md §3, §5 의 결정 사항을 코드에 반영

[참고 문서]
    METHODOLOGY.md  — 각 기본값·필드의 통계적 근거
"""

from __future__ import annotations

from typing import Literal, Optional
from datetime import datetime                              # noqa: F401  (outputs 에서 사용 가능)

from pydantic import BaseModel, Field


# ════════════════════════════════════════════════════════════════
# f_demand — 수요 예측 입출력 (SARIMA + intervention 지원)
# ════════════════════════════════════════════════════════════════

class DemandInput(BaseModel):
    """f_demand 함수 입력 스키마.

    METHODOLOGY.md §3~§5 에 근거하여 기본값이 설정되어 있다.
    """

    # 업종 코드 — C22(고무·플라스틱), C25(금속가공)
    industry_code: Literal["C22", "C25"]

    # 예측 대상 연월 — "YYYY-MM" 형식
    target_period: str = Field(pattern=r"^\d{4}-\d{2}$")

    # 학습에 사용할 과거 개월 수 — 기본 120 (METHODOLOGY.md §3)
    # 최소 12 (계절성 1주기), 최대 122 (보유 데이터 총량)
    lookback_months: int = Field(ge=12, le=122, default=120)

    # 신뢰수준 — 기본 0.95 (SCM 교과서 표준)
    confidence_level: float = Field(ge=0.5, le=0.99, default=0.95)

    # 예측 모델 선택
    #   - moving_avg : 베이스라인 (tail(3) 평균)
    #   - arima      : 하위 호환 (seasonal=False)
    #   - sarima     : ⭐ 기본값 — auto_arima(seasonal=True, m=12) + 선택적 exog
    #   - prophet    : Prophet 모델 (연간 계절성 + 선택적 add_regressor)
    model: Literal["moving_avg", "arima", "sarima", "prophet"] = "sarima"

    # ── 특이치 처리 — METHODOLOGY.md §5 ──
    # "none"         : 원본 시계열 그대로 학습
    # "winsorize"    : 1%~99% quantile 로 양극단 클리핑 (간단 대안)
    # "intervention" : ⭐ 기본 — SARIMAX 외생변수 더미 / Prophet add_regressor 로 개입분석 적용
    handle_outliers: Literal["none", "winsorize", "intervention"] = "intervention"

    # 개입 창 — 기본 2020-03 ~ 2021-06 (METHODOLOGY.md §5.3 근거)
    # handle_outliers != "intervention" 이면 무시됨
    intervention_start: str = Field(default="2020-03", pattern=r"^\d{4}-\d{2}$")
    intervention_end: str = Field(default="2021-06", pattern=r"^\d{4}-\d{2}$")


class DemandOutput(BaseModel):
    """f_demand 함수 출력 스키마.

    모든 수치는 '지수 단위' (2020=100). 개수 환산은 하류 f_min_production 에서.
    """

    # 에코백
    industry_code: str
    target_period: str

    # 예측 수치
    mean: float
    std: float
    ci_lower: float
    ci_upper: float
    confidence_level: float

    # 메타정보 (재현성)
    model_used: str
    training_period: str                  # "2016-03 ~ 2026-02" 형식
    n_observations: int

    # ── 개입분석 메타 — 투명성 ──
    # intervention_applied=True 이면 Synthesizer 가 보고서에 "COVID 기간을 외생변수로 처리" 문장 삽입
    intervention_applied: bool = False
    # SARIMAX 가 추정한 개입 계수 β — 양수면 COVID 가 수요 상승 방향, 음수면 하락
    # 값 자체보다 "부호와 크기" 가 해석 포인트
    intervention_beta: Optional[float] = None


# ════════════════════════════════════════════════════════════════
# f_production_trend — 생산 활동 추세 (보조 신호)
# ════════════════════════════════════════════════════════════════

class ProductionTrendInput(BaseModel):
    """f_production_trend 입력. 최근 구간의 추세 방향만 파악."""
    industry_code: Literal["C22", "C25"]
    lookback_months: int = Field(ge=6, le=122, default=12)


class ProductionTrendOutput(BaseModel):
    """f_production_trend 출력."""
    industry_code: str
    recent_mean: float
    yoy_change_pct: float
    trend_slope: float
    signal: Literal["증가", "감소", "횡보"]


# ════════════════════════════════════════════════════════════════
# f_capacity — 공장 생산 능력 상한
# ════════════════════════════════════════════════════════════════

class CapacityInput(BaseModel):
    """f_capacity 입력."""
    kamp_params_path: str = "data/processed/kamp_capacity_params.json"
    planned_hours_per_month: float = Field(gt=0, default=160.0)
    uptime_ratio_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class CapacityOutput(BaseModel):
    """f_capacity 출력. 월 단위 양품 생산 능력 상한."""
    cycle_time_sec: float
    uptime_ratio: float
    defect_rate: float
    planned_hours_per_month: float
    theoretical_units: int
    effective_units: int
    dataset_source: str
    extracted_at: str


# ════════════════════════════════════════════════════════════════
# f_min_production — 최소 권장 생산량 (핵심 함수)
# ════════════════════════════════════════════════════════════════

class MinProductionInput(BaseModel):
    """f_min_production 입력."""
    demand: DemandOutput
    capacity: CapacityOutput
    alpha: float = Field(default=0.95, ge=0.5, le=0.99)
    index_to_unit_scale: float = Field(default=1.0, gt=0)


class MinProductionOutput(BaseModel):
    """f_min_production 출력."""
    recommended_min: float
    demand_upper_bound: float
    capacity_ceiling: float
    binding_constraint: Literal["수요", "공급능력", "동일"]
    slack: float
    unit: Literal["지수", "개수"]
    rationale: str


# ════════════════════════════════════════════════════════════════
# f_report — 자연어 보고서 생성
# ════════════════════════════════════════════════════════════════

class ReportInput(BaseModel):
    """f_report 입력."""
    demand: DemandOutput
    capacity: CapacityOutput
    recommendation: MinProductionOutput
    production_trend: Optional[ProductionTrendOutput] = None
    query_echo: str
    plan_id: str


class ReportOutput(BaseModel):
    """f_report 출력."""
    markdown: str
    word_count: int
    cited_plan_id: str
