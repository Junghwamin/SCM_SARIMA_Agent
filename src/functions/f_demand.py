"""
src/functions/f_demand.py — 수요 예측 함수 (Layer 2) [code_v3_sarima]

[역할]
    KOSIS 출하지수 시계열을 입력받아 target_period 의 수요를 예측한다.
    출력은 점 예측(mean) 과 불확실성(std, ci_lower, ci_upper).

[code_v2 대비 핵심 변경]
    1. **SARIMA(p,d,q)(P,D,Q,12) 가 기본 모델** — 연간 계절성을 1급 변수로 다룸
       `pmdarima.auto_arima(seasonal=True, m=12)` 사용.
       기존 `arima` 옵션은 seasonal=False 하위 호환 경로로 유지.
    2. **개입분석 (Intervention Analysis)** — Box & Tiao (1975) 고전 기법 적용
       `handle_outliers="intervention"` 시 COVID 기간(기본 2020-03~2021-06) 을
       SARIMAX 외생변수 더미 또는 Prophet add_regressor 로 명시 주입.
       → 학습 구간 전체(120개월) 활용하면서 shock 오염 방지.
    3. **winsorize 간단 대안** — q01~q99 클리핑 (handle_outliers="winsorize")

[설계 참고] METHODOLOGY.md §4~§5

[왜 지수 단위를 유지하나]
    KOSIS 는 2020=100 기준 지수만 제공. 개수 환산은 기준연도 절대량이
    공개되지 않아 불가능. 본 함수는 '지수 단위 예측' 을 출력하고,
    개수 환산이 필요한 경우는 하류 f_min_production 에서 scale 파라미터로 처리.
"""

from __future__ import annotations

import warnings                                     # 통계 라이브러리 경고 억제
from typing import Optional, Tuple

import numpy as np                                  # 외생변수 ndarray 구성
import pandas as pd                                 # 시계열 조작
from scipy import stats                             # 정규분포 CI 계산 (moving_avg 경로)

from src.paths import kosis_csv                     # KOSIS CSV 경로 헬퍼
from src.schemas import DemandInput, DemandOutput


# ════════════════════════════════════════════════════════════════
# 데이터 로드
# ════════════════════════════════════════════════════════════════

def _load_kosis_shipment(industry_code: str) -> pd.Series:
    """KOSIS 출하지수 CSV 를 읽어 DatetimeIndex 를 가진 Series 반환.

    CSV 포맷: columns = ["연월", "출하지수", ...]. "연월" 은 "YYYY-MM" 문자열.
    """
    path = kosis_csv(industry_code)
    df = pd.read_csv(path, encoding="utf-8-sig")

    # "연월" 을 DatetimeIndex 로 변환 — 월초 타임스탬프
    df["연월"] = pd.to_datetime(df["연월"].astype(str) + "-01")
    df = df.sort_values("연월").reset_index(drop=True)
    df = df.set_index("연월")

    return df["출하지수"].astype(float)


# ════════════════════════════════════════════════════════════════
# 개입 지시 함수 (Intervention Indicator) — 핵심 방법론
# ════════════════════════════════════════════════════════════════

def _build_intervention_dummy(
    index: pd.DatetimeIndex,
    start: str,
    end: str,
) -> np.ndarray:
    """개입 창 안의 월에 1, 밖에 0 인 지시 벡터 생성.

    Args:
        index : 학습 구간 또는 예측 시점의 DatetimeIndex (또는 단일 Timestamp 리스트)
        start : "YYYY-MM" — 개입 시작 (포함)
        end   : "YYYY-MM" — 개입 종료 (포함)

    Returns:
        shape (n, 1) ndarray — pmdarima 의 X 인자 규격 (2D 요구)

    [설계 참고] METHODOLOGY.md §5.4 — SARIMAX 외생변수 구현
    """
    start_ts = pd.Timestamp(start + "-01")
    # end 는 해당 월의 마지막 날까지 포함하도록 월말로 확장
    end_ts = pd.Timestamp(end + "-01") + pd.offsets.MonthEnd(0)

    idx = pd.DatetimeIndex(index)
    in_range = ((idx >= start_ts) & (idx <= end_ts)).astype(int)
    return in_range.reshape(-1, 1)


# ════════════════════════════════════════════════════════════════
# 단순 특이치 처리 — winsorization
# ════════════════════════════════════════════════════════════════

def _winsorize(series: pd.Series, q_low: float = 0.01, q_high: float = 0.99) -> pd.Series:
    """양 극단 분위수로 클리핑 — 정보 폐기 없이 극단값 영향 축소.

    [언제 쓰는가]
        handle_outliers="winsorize" 경로. 개입분석을 쓰기 어려운 상황
        (예: 개입 창을 모르거나, 여러 작은 shock 이 산재) 용 간단 대안.
    """
    lo = series.quantile(q_low)
    hi = series.quantile(q_high)
    return series.clip(lower=lo, upper=hi)


# ════════════════════════════════════════════════════════════════
# 모델 구현 — 각 함수는 (학습 시리즈, exog) 받아 (μ, σ, β 또는 None) 반환
# ════════════════════════════════════════════════════════════════

def _forecast_moving_average(
    series: pd.Series,
) -> Tuple[float, float, Optional[float]]:
    """3개월 단순 이동평균 — 베이스라인.

    μ = 최근 3개월 평균, σ = 학습 구간 표본 표준편차.
    lookback 길이에 μ 는 무관, σ 만 의존.
    """
    mean = float(series.tail(3).mean())
    std = float(series.std(ddof=1))
    return mean, std, None


def _forecast_arima(
    series: pd.Series,
) -> Tuple[float, float, Optional[float]]:
    """ARIMA (비계절) — 하위 호환 경로. SARIMA 가 도입되었으니 명시 선택 시에만 사용.

    seasonal=False 는 `code_v2` 시대의 ARIMA 결과를 재현하기 위해 유지.
    """
    import pmdarima as pm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pm.auto_arima(
            series.values,
            seasonal=False,
            suppress_warnings=True,
            error_action="ignore",
            stepwise=True,
        )

    forecast, conf_int = model.predict(n_periods=1, return_conf_int=True, alpha=0.05)
    mean = float(forecast[0])
    # 95% CI 반폭 = 1.96σ
    half_width = (conf_int[0][1] - conf_int[0][0]) / 2.0
    std = float(half_width / 1.96)
    return mean, std, None


def _forecast_sarima(
    series: pd.Series,
    exog_train: Optional[np.ndarray] = None,
    exog_forecast: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> Tuple[float, float, Optional[float]]:
    """⭐ SARIMA(p,d,q)(P,D,Q,12) + 선택적 exog — 본 프로젝트 기본 모델.

    [핵심 설정]
        - seasonal=True, m=12 : 월별 연간 주기 강제
        - exog 주어지면 SARIMAX 모드 — 개입분석 활성화
        - stepwise=True : AIC 기반 단계적 검색 (전수 검색 대비 10배+ 빠름)

    [반환 β]
        exog 가 주어지고 학습이 성공하면 개입 계수 β 를 함께 반환.
        pmdarima 의 `params_` 속성에서 exog 관련 계수 추출 시도,
        실패 시 None (Synthesizer 가 해당 문구 생략).
    """
    import pmdarima as pm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pm.auto_arima(
            series.values,
            X=exog_train,                 # exog_train 이 None 이면 순수 SARIMA
            seasonal=True, m=12,
            suppress_warnings=True,
            error_action="ignore",
            stepwise=True,
        )

    forecast, conf_int = model.predict(
        n_periods=1,
        X=exog_forecast,                  # 예측 시점의 더미 값 (대부분 [[0]])
        return_conf_int=True,
        alpha=alpha,
    )
    mean = float(forecast[0])

    # z-score 환산 — alpha 에 따른 반폭/σ 비율
    #   alpha=0.05 → z=1.96 → half = 1.96σ
    z = float(stats.norm.ppf(1 - alpha / 2))
    half_width = (conf_int[0][1] - conf_int[0][0]) / 2.0
    std = float(half_width / z) if z > 0 else float(half_width)

    # 개입 계수 β 추출 (best-effort)
    beta: Optional[float] = None
    if exog_train is not None:
        try:
            params = model.params()
            # pmdarima 의 params 는 순서가 [intercept(opt), ar, ma, ..., exog, sigma²] 구조.
            # exog 는 sigma² 직전 위치에 있음. 정확한 인덱싱은 모델 구조에 따라 달라지므로
            # 명확히 잡을 수 있는 경우만 채택: params 에 "x" 또는 "covid" 키가 있으면 사용.
            names = getattr(model, "arima_res_", None)
            if names is not None:
                param_series = names.params
                for k in param_series.index:
                    if str(k).lower().startswith("x") or "covid" in str(k).lower():
                        beta = float(param_series[k])
                        break
        except Exception:
            beta = None

    return mean, std, beta


def _forecast_prophet(
    series: pd.Series,
    exog_train: Optional[np.ndarray] = None,
    exog_forecast: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> Tuple[float, float, Optional[float]]:
    """Prophet + 선택적 add_regressor(COVID).

    Prophet 의 `yearly_seasonality=True` 는 본 프로젝트에서 기본 활성 —
    월별 데이터에서 연 주기 성분을 Fourier 근사로 학습.
    """
    from prophet import Prophet

    df = pd.DataFrame({"ds": series.index, "y": series.values})

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=1 - alpha,
    )

    # 개입 모드: add_regressor 로 COVID 외생 신호 주입
    use_intervention = exog_train is not None
    if use_intervention:
        model.add_regressor("covid")
        df["covid"] = exog_train.flatten().astype(float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(df)

    future = model.make_future_dataframe(periods=1, freq="MS")
    if use_intervention:
        # 학습 구간 + 예측 시점의 covid 값 연결
        forecast_vals = exog_forecast.flatten() if exog_forecast is not None else np.array([0.0])
        future["covid"] = np.concatenate([exog_train.flatten(), forecast_vals]).astype(float)

    forecast = model.predict(future)
    last = forecast.iloc[-1]

    mean = float(last["yhat"])
    z = float(stats.norm.ppf(1 - alpha / 2))
    half_width = float(last["yhat_upper"] - last["yhat_lower"]) / 2.0
    std = float(half_width / z) if z > 0 else float(half_width)

    # β 추출 — Prophet 의 extra_regressors 계수는 `model.params["beta"]` 에서 일부 접근 가능하나
    # Prophet 내부 scaling 적용 여부로 해석이 까다로움. 투명성 우선으로 None 반환 (요약에서 생략).
    return mean, std, None


# ════════════════════════════════════════════════════════════════
# 메인 함수
# ════════════════════════════════════════════════════════════════

def f_demand(inp: DemandInput) -> DemandOutput:
    """수요 예측 함수.

    [플로우]
        1) KOSIS CSV 로드 → 출하지수 Series
        2) target_period 직전까지의 lookback_months 개월 학습 구간 슬라이싱
        3) handle_outliers 분기:
           - "none"         : 원본 그대로
           - "winsorize"    : q01~q99 클리핑
           - "intervention" : 개입 더미 생성 → SARIMAX/Prophet exog 로 주입
        4) 모델별 _forecast_* 호출 → (μ, σ, β)
        5) 신뢰구간 = μ ± z_α × σ 로 계산
        6) DemandOutput 반환 (intervention 메타 포함)
    """

    # 1) 전체 시계열 로드
    full_series = _load_kosis_shipment(inp.industry_code)

    # 2) 학습 구간 슬라이싱
    target_ts = pd.Timestamp(inp.target_period + "-01")
    train_end = target_ts - pd.DateOffset(months=1)
    train_start = train_end - pd.DateOffset(months=inp.lookback_months - 1)
    train_series = full_series.loc[train_start:train_end]

    if len(train_series) < 12:
        raise ValueError(
            f"학습 데이터 부족: {len(train_series)}개월. "
            f"target={inp.target_period}, lookback={inp.lookback_months} 조합 확인 필요."
        )

    # 3) 특이치 처리 분기
    exog_train: Optional[np.ndarray] = None
    exog_forecast: Optional[np.ndarray] = None
    intervention_applied = False

    if inp.handle_outliers == "winsorize":
        # 학습 시리즈만 변형, exog 는 사용 안 함
        train_series = _winsorize(train_series)
    elif inp.handle_outliers == "intervention":
        # 학습 구간과 예측 시점에 대한 더미 동시 생성
        exog_train = _build_intervention_dummy(
            train_series.index, inp.intervention_start, inp.intervention_end,
        )
        exog_forecast = _build_intervention_dummy(
            pd.DatetimeIndex([target_ts]),
            inp.intervention_start, inp.intervention_end,
        )
        intervention_applied = True
    # "none" : 아무 처리 안 함

    # 4) 모델 분기
    alpha = 1 - inp.confidence_level
    if inp.model == "moving_avg":
        mean, std, beta = _forecast_moving_average(train_series)
    elif inp.model == "arima":
        mean, std, beta = _forecast_arima(train_series)
    elif inp.model == "sarima":
        mean, std, beta = _forecast_sarima(train_series, exog_train, exog_forecast, alpha)
    elif inp.model == "prophet":
        mean, std, beta = _forecast_prophet(train_series, exog_train, exog_forecast, alpha)
    else:
        # Pydantic Literal 이 이미 막지만 방어적 assertion
        raise ValueError(f"알 수 없는 모델: {inp.model}")

    # 5) 신뢰구간 — 모델이 제공하는 std 에 z_α 곱함
    # SARIMA/ARIMA/Prophet 은 내부 CI 계산 후 std 로 역변환한 값을 반환하므로 동일 공식 적용
    z = float(stats.norm.ppf(1 - alpha / 2))
    ci_lower = mean - z * std
    ci_upper = mean + z * std

    # 6) 출력 조립
    training_period = f"{train_series.index[0].strftime('%Y-%m')} ~ {train_series.index[-1].strftime('%Y-%m')}"
    return DemandOutput(
        industry_code=inp.industry_code,
        target_period=inp.target_period,
        mean=mean,
        std=std,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=inp.confidence_level,
        model_used=inp.model,
        training_period=training_period,
        n_observations=int(len(train_series)),
        intervention_applied=intervention_applied,
        intervention_beta=beta,
    )
