"""
tests/test_f_min_production.py — 핵심 함수 f_min_production 단위 테스트

[목적]
    FUNCTIONS.md §7 에 제시한 테스트 시나리오를 실행 가능한 형태로 구현.
    이 테스트가 통과하면 논문 §3의 '함수 라이브러리 순수성' 주장 입증.

[실행]
    cd 생산\ 및\ 운영관리\ 학회
    python -m pytest code_v2/tests/test_f_min_production.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

# code_v2/ 를 sys.path에 추가 — pytest가 src.* 모듈을 찾게 해줌
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import pytest                                          # 테스트 프레임워크

from src.schemas import (
    DemandOutput,
    CapacityOutput,
    MinProductionInput,
    MinProductionOutput,
)
from src.functions import f_min_production


# ════════════════════════════════════════════════════════════════
# 테스트 Fixture — 재사용 가능한 더미 데이터
# ════════════════════════════════════════════════════════════════

def _make_demand(mean: float, std: float) -> DemandOutput:
    """임의의 수요 예측 결과를 만드는 팩토리."""
    # CI는 대략 95% 구간을 가정 — 정확도는 테스트 목적에 중요하지 않음
    return DemandOutput(
        industry_code="C22",
        target_period="2026-03",
        mean=mean,
        std=std,
        ci_lower=mean - 1.96 * std,
        ci_upper=mean + 1.96 * std,
        confidence_level=0.95,
        model_used="moving_avg",
        training_period="2023-03 ~ 2026-02",
        n_observations=36,
    )


def _make_capacity(effective: int) -> CapacityOutput:
    """임의의 공급 능력 결과 팩토리."""
    return CapacityOutput(
        cycle_time_sec=59.52,
        uptime_ratio=0.85,
        defect_rate=0.0089,
        planned_hours_per_month=160.0,
        theoretical_units=9677,
        effective_units=effective,
        dataset_source="test",
        extracted_at="2026-04-15T00:00:00+09:00",
    )


# ════════════════════════════════════════════════════════════════
# 실제 테스트 케이스
# ════════════════════════════════════════════════════════════════

def test_demand_binding_when_demand_below_capacity():
    """수요 상한 < 공급 상한 → 수요 바인딩 판정 & 권고 = 수요 상한."""

    # 수요 평균 80, std 5 → 95% 상한 ≈ 80 + 1.645 × 5 = 88.2 (alpha=0.95, 단측)
    demand = _make_demand(mean=80.0, std=5.0)
    # 공급 상한은 충분히 큼 — 100개
    capacity = _make_capacity(effective=100)

    result: MinProductionOutput = f_min_production(MinProductionInput(
        demand=demand,
        capacity=capacity,
        alpha=0.95,
        index_to_unit_scale=1.0,
    ))

    # 판정 확인 — Binding은 "수요"
    assert result.binding_constraint == "수요"
    # 권고치는 수요 상한 — 부동소수점 근사 비교
    assert result.recommended_min == pytest.approx(88.2, rel=0.02)
    # slack은 양수 (여유 있음)
    assert result.slack > 0
    # rationale에 "수요" 관련 문구 포함
    assert "수요 상한" in result.rationale


def test_capacity_binding_when_capacity_below_demand():
    """공급 상한 < 수요 상한 → 공급능력 바인딩 & 권고 = 공급 상한."""

    # 수요 평균 120, std 10 → 95% 상한 ≈ 120 + 1.645 × 10 = 136.45
    demand = _make_demand(mean=120.0, std=10.0)
    # 공급 상한은 100으로 제한
    capacity = _make_capacity(effective=100)

    result = f_min_production(MinProductionInput(
        demand=demand, capacity=capacity, alpha=0.95, index_to_unit_scale=1.0,
    ))

    # 공급 바인딩 판정
    assert result.binding_constraint == "공급능력"
    # 권고치는 공급 상한 (정확히 100)
    assert result.recommended_min == pytest.approx(100.0)
    # slack은 음수 (수요 초과)
    assert result.slack < 0
    # rationale에 불가능 시사 문구 포함
    assert "병목" in result.rationale or "불가능" in result.rationale


def test_reproducibility_same_input_same_output():
    """동일 입력에 대해 두 번 호출해도 같은 결과 (순수함수 증명)."""

    demand = _make_demand(mean=95.0, std=6.0)
    capacity = _make_capacity(effective=110)
    args = MinProductionInput(
        demand=demand, capacity=capacity, alpha=0.95, index_to_unit_scale=1.0,
    )

    # 두 번 실행 — 결과가 완전히 동일해야 함
    r1 = f_min_production(args)
    r2 = f_min_production(args)

    # Pydantic 모델의 == 비교는 필드별 값 비교 — 완전 일치 검증
    assert r1 == r2


def test_alpha_sensitivity_higher_alpha_yields_higher_recommendation():
    """α가 클수록 권고 상한이 커진다 (더 보수적)."""

    demand = _make_demand(mean=90.0, std=10.0)
    capacity = _make_capacity(effective=200)    # 공급 충분 — 수요 바인딩 유지

    # 서로 다른 α로 호출
    r_90 = f_min_production(MinProductionInput(
        demand=demand, capacity=capacity, alpha=0.90, index_to_unit_scale=1.0))
    r_95 = f_min_production(MinProductionInput(
        demand=demand, capacity=capacity, alpha=0.95, index_to_unit_scale=1.0))
    r_99 = f_min_production(MinProductionInput(
        demand=demand, capacity=capacity, alpha=0.99, index_to_unit_scale=1.0))

    # 엄격 증가 — α 커지면 z_α 커지고 demand_upper도 커짐
    assert r_90.recommended_min < r_95.recommended_min < r_99.recommended_min


def test_binding_exactly_equal_case():
    """수요 상한과 공급 상한이 거의 같을 때 '동일' 판정."""

    # 수요 평균 100, std → 95% 단측 상한 ≈ 100 (std=0으로 설정 시)
    demand = _make_demand(mean=100.0, std=0.0)
    capacity = _make_capacity(effective=100)

    result = f_min_production(MinProductionInput(
        demand=demand, capacity=capacity, alpha=0.95, index_to_unit_scale=1.0,
    ))

    # std=0이면 demand_upper = 100 = capacity_ceiling → "동일"
    assert result.binding_constraint == "동일"
