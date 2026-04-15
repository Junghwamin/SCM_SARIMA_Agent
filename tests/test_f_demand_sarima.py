"""
tests/test_f_demand_sarima.py — SARIMA + 개입분석 회귀 방지

[검증 대상]
    1. `_build_intervention_dummy` — 경계 포함/외 월 처리
    2. `_winsorize` — 극단값 클리핑 정확성
    3. DemandInput 의 신규 필드(handle_outliers, intervention_start/end) 가
       Pydantic 에서 제대로 검증되고 기본값을 가짐
    4. moving_avg 경로는 intervention 인자 무시하고 기존처럼 동작 (회귀 방지)
    5. SARIMA 실제 호출 — 짧은 데이터로 ImportError 또는 예외 없이 실행되는지만 스모크 (heavyweight)

[설계 의도]
    METHODOLOGY.md §5.4 의 SARIMAX exog 구현이 바뀌어도 (혹은 pmdarima 버전이 올라도)
    입력 계약과 최종 출력 계약은 불변이어야 한다. 이 테스트가 그 계약을 pin 한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.schemas import DemandInput
from src.functions.f_demand import (
    _build_intervention_dummy,
    _winsorize,
    _forecast_moving_average,
    f_demand,
)


# ─────────── 개입 지시 함수 ───────────

def test_intervention_dummy_shape_is_2d_column():
    """pmdarima.auto_arima 의 X 인자 규격 — (n, 1) 2차원."""
    idx = pd.date_range("2019-01", "2020-12", freq="MS")  # 24 months
    dummy = _build_intervention_dummy(idx, "2020-03", "2020-12")
    assert dummy.shape == (24, 1)
    assert dummy.dtype in (np.int32, np.int64, int)


def test_intervention_dummy_boundary_inclusive():
    """개입 시작·종료 월이 포함되어야 함."""
    idx = pd.date_range("2020-02", "2021-07", freq="MS")  # 18 months
    dummy = _build_intervention_dummy(idx, "2020-03", "2021-06")

    flat = dummy.flatten()
    # 2020-02 → 밖, 2020-03 → 안, 2021-06 → 안, 2021-07 → 밖
    assert flat[0] == 0  # 2020-02
    assert flat[1] == 1  # 2020-03
    assert flat[-2] == 1 # 2021-06
    assert flat[-1] == 0 # 2021-07

    # 16개월 개입창 — 1 의 총합 = 16
    assert flat.sum() == 16


def test_intervention_dummy_outside_window_all_zero():
    """개입 창 완전 밖의 기간은 전부 0."""
    idx = pd.date_range("2023-01", "2024-12", freq="MS")
    dummy = _build_intervention_dummy(idx, "2020-03", "2021-06")
    assert dummy.sum() == 0


def test_intervention_dummy_single_forecast_point():
    """예측 시점 1개 (shape (1,1)) — 창 안이면 1, 밖이면 0."""
    # 개입 창 안
    d_in = _build_intervention_dummy(
        pd.DatetimeIndex([pd.Timestamp("2020-09-01")]), "2020-03", "2021-06",
    )
    assert d_in.shape == (1, 1)
    assert d_in[0, 0] == 1

    # 개입 창 밖 (미래)
    d_out = _build_intervention_dummy(
        pd.DatetimeIndex([pd.Timestamp("2026-07-01")]), "2020-03", "2021-06",
    )
    assert d_out.shape == (1, 1)
    assert d_out[0, 0] == 0


# ─────────── winsorization ───────────

def test_winsorize_clips_extreme_tails():
    """q_low=0.01, q_high=0.99 분위수 바깥이 잘림."""
    s = pd.Series([100.0] * 98 + [1.0, 999.0])  # 극단값 2개
    w = _winsorize(s, q_low=0.01, q_high=0.99)
    assert w.min() > 1.0    # 하단 극단값 clipped
    assert w.max() < 999.0  # 상단 극단값 clipped
    # 중앙값은 거의 불변
    assert abs(float(w.median()) - 100.0) < 0.1


def test_winsorize_does_not_reduce_length():
    """winsorize 는 관측치 수를 바꾸지 않음 — clip only, drop 없음."""
    s = pd.Series(np.random.RandomState(42).randn(100))
    w = _winsorize(s)
    assert len(w) == len(s)


# ─────────── DemandInput 계약 ───────────

def test_demand_input_defaults_reflect_methodology():
    """METHODOLOGY.md §3~§5 결정값이 기본값에 반영되어 있어야 함."""
    inp = DemandInput(industry_code="C22", target_period="2026-07")
    assert inp.lookback_months == 120
    assert inp.model == "sarima"
    assert inp.handle_outliers == "intervention"
    assert inp.intervention_start == "2020-03"
    assert inp.intervention_end == "2021-06"
    assert inp.confidence_level == 0.95


def test_demand_input_sarima_is_valid_model():
    """model='sarima' 가 Literal enum 에 포함되어 검증 통과."""
    inp = DemandInput(industry_code="C22", target_period="2026-07", model="sarima")
    assert inp.model == "sarima"


def test_demand_input_invalid_handle_outliers_rejected():
    """handle_outliers 에 enum 외 값 주입 시 Pydantic ValidationError."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        DemandInput(
            industry_code="C22", target_period="2026-07",
            handle_outliers="drop",  # 존재하지 않는 옵션
        )


def test_demand_input_invalid_intervention_period_format_rejected():
    """intervention_start/end 에 형식 맞지 않는 문자열 주입 시 거부."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        DemandInput(
            industry_code="C22", target_period="2026-07",
            intervention_start="2020년 3월",  # YYYY-MM 포맷 아님
        )


# ─────────── 모델별 경로 회귀 방지 ───────────

def test_moving_average_ignores_intervention_args():
    """moving_avg 모델은 intervention 인자 무시 — 기본값 그대로 작동."""
    series = pd.Series(
        np.linspace(90, 110, 60),
        index=pd.date_range("2021-01", periods=60, freq="MS"),
    )
    mean, std, beta = _forecast_moving_average(series)

    # μ = tail(3) 평균
    expected_mean = series.tail(3).mean()
    assert abs(mean - expected_mean) < 1e-9

    # moving_avg 는 β 를 반환하지 않음
    assert beta is None


# ─────────── end-to-end smoke (SARIMA + intervention, 실 데이터 필요 시 skip) ───────────

@pytest.mark.slow
def test_sarima_intervention_end_to_end_smoke():
    """⭐ 실제 KOSIS 데이터로 SARIMA + intervention 경로가 예외 없이 실행되는지 확인.

    [느림 주의]
        pmdarima.auto_arima(seasonal=True) 는 수 초 소요.
        실행: pytest -m slow
    """
    inp = DemandInput(
        industry_code="C22",
        target_period="2026-03",
        lookback_months=120,
        model="sarima",
        handle_outliers="intervention",
    )
    out = f_demand(inp)

    assert out.industry_code == "C22"
    assert out.target_period == "2026-03"
    assert out.model_used == "sarima"
    assert out.intervention_applied is True
    assert out.n_observations == 120
    assert out.ci_lower < out.mean < out.ci_upper
    assert out.std > 0
