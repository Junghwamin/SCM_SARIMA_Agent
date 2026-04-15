"""
src/functions/f_min_production.py — 최소 권장 생산량 산출 (Layer 2, 핵심 함수)

[본 논문의 핵심 기여가 담긴 함수]
    수요 예측 상한과 공급 능력 상한 중 작은 값을 권고한다.

    recommended_min = min(μ + z_α × σ,  C_max)

[왜 이 설계가 v2의 핵심인가]
    v1에서는 EOQ, safety stock, reorder point 각각에 운영 파라미터(S, H, L) 필요.
    v2는 그 모든 것을 제거하고 "수요 신뢰상한 vs 공급 상한"이라는 두 수치만 사용.
    → 공개 데이터만으로 100% 재현 가능.

[단위 통합 처리]
    수요는 지수 단위, 공급 능력은 개수 단위 → 비교하려면 하나로 맞춰야 함.
    본 함수는 index_to_unit_scale 파라미터로 두 가지 모드 지원:
      - scale=1.0: 지수 단위로 공급을 '역정규화' (본 연구 기본)
      - scale=다른값: 수요를 개수로 환산 (실무 확장 시)
"""

from __future__ import annotations

from scipy.stats import norm                             # 신뢰구간 z_α 계산

from src.schemas import MinProductionInput, MinProductionOutput


def f_min_production(inp: MinProductionInput) -> MinProductionOutput:
    """수요·공급 상한을 결합해 최소 권장 생산량을 산출한다.

    [절차]
        1) 수요 상한 계산: μ + z_α × σ
        2) 공급 상한을 수요와 동일 단위로 변환
        3) 두 상한의 min을 권고치로 결정
        4) 어느 쪽이 binding 제약인지 판정
        5) 여유량(slack)과 rationale 문장 생성
    """

    # 업스트림 결과 꺼내기 — 객체 참조를 짧게 alias
    demand = inp.demand
    capacity = inp.capacity

    # 1) 수요 상한 — 양측 신뢰구간의 상한만 사용 (min_production은 'at least' 개념이므로)
    # alpha=0.95 → (1+0.95)/2 = 0.975 → norm.ppf(0.975) ≈ 1.96
    # alpha=0.95로 두되 한쪽 꼬리만 쓴다면 norm.ppf(0.95) = 1.645 사용 (단측 검정)
    # 본 연구는 보수적 접근 — 단측 상한을 쓴다: z_α = norm.ppf(α)
    z_alpha = float(norm.ppf(inp.alpha))

    # σ 는 업스트림 f_demand가 추정한 예측 표준편차 (지수 단위)
    demand_upper = demand.mean + z_alpha * demand.std

    # 2) 공급 상한을 지수 단위로 변환
    # index_to_unit_scale = 1.0 이면 공급 개수를 '지수 스케일'로 나눠 사용
    # 예: capacity.effective_units=8153, scale=1.0 → 지수 8153 (의미론적으로는 이상하지만 숫자 비교는 가능)
    #
    # 더 정확한 접근: base_year_volume(지수 100이 몇 개인지)으로 나누기
    # 이 설정은 data/processed/industry_config.json의 base_year_volume 사용.
    # 본 함수는 "호출자가 적절한 scale을 전달" 책임을 지게 함 → 함수의 단순성·순수성 유지.
    capacity_ceiling = capacity.effective_units / inp.index_to_unit_scale

    # 3) 최종 권고치 결정 — 두 상한 중 작은 값
    # 수요가 공급보다 크면 공급이 병목 → 공급을 권고 (더 만들 수 없으니까)
    # 공급이 수요보다 크면 수요가 병목 → 수요 상한을 권고 (그 이상은 낭비)
    recommended_min = min(demand_upper, capacity_ceiling)

    # 4) Binding 제약 판정 — 단순 비교 후 라벨링
    # 부동소수점 비교의 오차를 허용하려 작은 epsilon 사용
    epsilon = 1e-6
    if abs(demand_upper - capacity_ceiling) < epsilon:
        binding = "동일"        # 거의 같을 때 — 이상적 균형 상태
    elif demand_upper < capacity_ceiling:
        binding = "수요"        # 공급 여유 — 수요 상한만큼만 생산해도 충분
    else:
        binding = "공급능력"    # 공급 한계 — 수요를 다 못 맞춤

    # 5) 여유량 slack 계산
    # slack > 0: 공급 여유 (수요 충족 후 남는 생산 여력)
    # slack < 0: 수요 초과 (공장 능력으로는 수요를 다 못 맞춤) — 경고 신호
    slack = capacity_ceiling - demand_upper

    # 6) 단위 라벨 — 환산 계수에 따라 의미가 달라지므로 명시
    # scale=1.0 기본값이면 '지수'로 해석 (수요와 같은 단위)
    unit_label = "지수" if inp.index_to_unit_scale == 1.0 else "개수"

    # 7) rationale — Synthesizer가 그대로 가져다 쓸 수 있는 완결형 문장
    # f-string으로 수치를 직접 박아넣어 LLM이 재계산하지 않도록 고정
    rationale = _build_rationale(
        industry_code=demand.industry_code,
        target_period=demand.target_period,
        demand_upper=demand_upper,
        capacity_ceiling=capacity_ceiling,
        binding=binding,
        alpha=inp.alpha,
    )

    # 최종 Pydantic 모델 반환 — 검증 실패 시 즉시 예외
    return MinProductionOutput(
        recommended_min=float(recommended_min),
        demand_upper_bound=float(demand_upper),
        capacity_ceiling=float(capacity_ceiling),
        binding_constraint=binding,
        slack=float(slack),
        unit=unit_label,
        rationale=rationale,
    )


def _build_rationale(
    industry_code: str,
    target_period: str,
    demand_upper: float,
    capacity_ceiling: float,
    binding: str,
    alpha: float,
) -> str:
    """권고의 근거를 한 문장으로 서술. Synthesizer는 이 문장을 수정 없이 활용."""

    # 신뢰수준을 퍼센트 문자열로 포맷 — "95.0%" 형태
    alpha_pct = f"{alpha * 100:.1f}%"

    # binding 값에 따라 다른 문장 템플릿 선택 — dict dispatch 패턴
    templates = {
        "수요": (
            f"{target_period} {industry_code} 업종의 {alpha_pct} 신뢰 수요 상한은 "
            f"지수 {demand_upper:.1f}이며, 공급 능력 상한 {capacity_ceiling:.1f}보다 낮아 "
            f"수요가 병목이다. 따라서 권고치는 수요 상한 {demand_upper:.1f}로 설정된다."
        ),
        "공급능력": (
            f"{target_period} {industry_code} 업종의 {alpha_pct} 신뢰 수요 상한은 "
            f"지수 {demand_upper:.1f}로 공급 능력 상한 {capacity_ceiling:.1f}를 초과한다. "
            f"공급이 병목이므로 권고치는 공급 상한 {capacity_ceiling:.1f}로 제한되며, "
            f"수요 전부 충족은 단일 공장 능력으로 불가능함을 시사한다."
        ),
        "동일": (
            f"{target_period} {industry_code} 업종의 수요 상한과 공급 능력이 "
            f"지수 {demand_upper:.1f} 수준에서 균형 상태에 있다."
        ),
    }

    # binding 키가 3개 중 하나임을 Pydantic이 보장 — KeyError 위험 없음
    return templates[binding]
