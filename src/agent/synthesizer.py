"""
src/agent/synthesizer.py — Plan 결과를 최종 보고서로 수합 (Layer 3)

[역할]
    Executor가 반환한 outputs dict에서 f_report 결과를 꺼내거나,
    f_report가 실행되지 않은 경우 직접 템플릿으로 보고서를 만든다.

[왜 f_report와 별도로 Synthesizer가 필요한가]
    - f_report는 Layer 2 '함수'로서 단독 실행 가능하고 순수성을 가진다.
    - Synthesizer는 Layer 3 '오케스트레이터'로서 DAG 전체 컨텍스트를 본다.
    - 예: Plan에 f_report 호출이 누락되어 있어도 Synthesizer가 보완 생성 가능.
"""

from __future__ import annotations

from typing import Any                                   # 유연한 outputs dict

from src.schemas import ReportInput, ReportOutput, MinProductionOutput, DemandOutput, CapacityOutput
from src.functions import f_report                       # 폴백 호출용


def synthesize(execution_result: dict[str, Any]) -> str:
    """Executor 결과에서 최종 Markdown 보고서를 추출하거나 생성한다.

    Args:
        execution_result: execute_plan()의 반환 dict.
                          "outputs"에 각 output_var별 결과 객체가 들어있음.

    Returns:
        Markdown 문자열.
    """

    outputs = execution_result["outputs"]
    plan_id = execution_result["plan_id"]

    # 1) Plan에 f_report가 포함되어 있었다면 그 결과를 사용
    # Convention: Planner가 output_var을 "final_report"로 명명하면 여기서 바로 추출
    for var_name, obj in outputs.items():
        if isinstance(obj, ReportOutput):
            return obj.markdown

    # 2) f_report 결과가 없다면 — Synthesizer가 직접 생성
    # 필요한 재료: demand, capacity, recommendation 세 가지. 없으면 불완전한 리포트
    demand = _find_output(outputs, DemandOutput)
    capacity = _find_output(outputs, CapacityOutput)
    recommendation = _find_output(outputs, MinProductionOutput)

    if demand is None or capacity is None or recommendation is None:
        # 필수 재료 부족 — 간소화된 메시지 반환
        # 완전 실패보다는 있는 정보라도 제공하는 것이 사용자 경험에 낫다
        return (
            f"# 보고서 생성 불가\n\n"
            f"Plan `{plan_id}` 실행 결과에 보고서 작성에 필요한 함수 결과가 부족합니다.\n"
            f"필요: f_demand, f_capacity, f_min_production\n"
            f"가용 출력: {list(outputs.keys())}\n"
        )

    # 재료를 모아 f_report로 폴백 호출 — f_report는 LLM 또는 템플릿을 자동 선택
    report_input = ReportInput(
        demand=demand,
        capacity=capacity,
        recommendation=recommendation,
        production_trend=None,       # Plan에 없었으면 None
        query_echo="(원 질의 정보 미기록)",
        plan_id=plan_id,
    )

    report_output = f_report(report_input)
    return report_output.markdown


def _find_output(outputs: dict[str, Any], cls: type) -> Any:
    """outputs에서 특정 Pydantic 타입의 첫 결과를 찾아 반환. 없으면 None."""

    # outputs는 {변수명: 결과객체} — 변수명은 Planner가 정하므로 타입 기반 탐색이 더 안전
    for _, obj in outputs.items():
        if isinstance(obj, cls):
            return obj

    # 해당 타입의 결과가 없으면 None 반환 (호출자가 처리)
    return None
