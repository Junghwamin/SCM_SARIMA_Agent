"""
src/functions/f_production_trend.py — 생산 활동 추세 (Layer 2, 보조 신호)

[역할]
    KOSIS 생산지수를 이용해 최근 구간의 추세 방향(증가/감소/횡보)을 분류한다.
    f_report가 '생산 활동은 감소 추세입니다' 같은 자연어 서술에 쓸 소재를 제공.

[f_demand와의 차이]
    - f_demand: 출하지수(수요 대리지표) 기반, 수치 예측이 목적
    - f_production_trend: 생산지수(공급측 활동량) 기반, 방향성만 출력

[왜 이것을 별도 함수로 두는가]
    f_demand에 섞으면 함수가 '예측 + 추세 서술'을 동시에 책임지게 되어
    단일책임원칙(SRP) 위반. 보조 신호는 독립 함수로 분리해 테스트·교체 용이.
"""

from __future__ import annotations

import numpy as np                                          # 선형회귀 기울기 계산
import pandas as pd                                         # CSV 로드 및 시계열 조작

# 스키마·경로 공유
from src.schemas import ProductionTrendInput, ProductionTrendOutput
from src.paths import kosis_csv


def _load_kosis_production(industry_code: str) -> pd.Series:
    """KOSIS 생산지수를 시계열 Series로 반환. f_demand의 로더와 다른 컬럼을 읽음."""

    # 같은 CSV 파일이지만 컬럼이 다름 — '생산지수'를 추출
    path = kosis_csv(industry_code)
    df = pd.read_csv(path, encoding="utf-8-sig")

    # 연월 문자열 → datetime 변환 후 인덱스 지정 (f_demand와 동일 패턴)
    df["연월"] = pd.to_datetime(df["연월"], format="%Y-%m")
    df = df.set_index("연월")

    # 이번엔 '생산지수' 추출 — 이 함수의 핵심 차이점
    return df["생산지수"].astype(float)


def f_production_trend(inp: ProductionTrendInput) -> ProductionTrendOutput:
    """최근 N개월 생산지수의 추세를 분석.

    [절차]
        1) 최근 lookback_months 구간 생산지수 추출
        2) 평균, 전년 동월 대비 변화율(YoY), 선형회귀 기울기 계산
        3) 기울기의 크기로 증가/감소/횡보 분류
    """

    # 전체 시계열 로드
    series = _load_kosis_production(inp.industry_code)

    # 1) 최근 lookback_months 구간 — tail은 시계열 끝에서 N개 반환
    recent = series.tail(inp.lookback_months)

    # 최근 구간 평균 — 단순 산술평균
    recent_mean = float(recent.mean())

    # 2) 전년 동월 대비 변화율 (Year-over-Year)
    # 최근 12개월 전 값과 비교해 (현재 - 과거) / 과거 × 100
    # 데이터가 12개월 이상일 때만 의미 있음 — 부족하면 NaN 처리
    if len(series) > 12:
        # .iloc[-1]은 마지막 값, .iloc[-13]은 13번째 뒤 (12개월 전) 값
        latest = series.iloc[-1]                            # 가장 최근 월
        year_ago = series.iloc[-13]                         # 12개월 전 (인덱스 -1이 최근이므로 -13)
        yoy_change_pct = float((latest - year_ago) / year_ago * 100.0)
    else:
        # 데이터 부족 시 0.0 반환 (NaN은 Pydantic이 거부할 수 있어 회피)
        yoy_change_pct = 0.0

    # 3) 선형회귀 기울기 계산 — np.polyfit으로 1차 다항식 피팅
    # x축: 0, 1, 2, ... N-1 (월 인덱스)
    # y축: 생산지수 값
    x = np.arange(len(recent))
    y = recent.values

    # polyfit(x, y, deg=1)은 [기울기, 절편] 반환. 첫 번째 요소만 필요.
    slope, _ = np.polyfit(x, y, 1)
    trend_slope = float(slope)

    # 방향 분류 — 임계값 ±0.3은 경험적 선택 (지수 값 범위와 월 간격을 고려)
    # 학회 심사 시 "왜 0.3?" 질문 대비해 논문에 정량 근거 명시 가능 (예: 표준편차의 x%)
    if trend_slope > 0.3:
        signal = "증가"
    elif trend_slope < -0.3:
        signal = "감소"
    else:
        signal = "횡보"

    # Pydantic 모델로 포장 — 타입 불일치는 여기서 즉시 발견됨
    return ProductionTrendOutput(
        industry_code=inp.industry_code,
        recent_mean=recent_mean,
        yoy_change_pct=yoy_change_pct,
        trend_slope=trend_slope,
        signal=signal,   # Literal["증가","감소","횡보"]와 일치해야 함 — 오타 나면 실행시 검증 실패
    )
