"""
src/agent/validator.py — Plan Validator (Layer 3)

[역할]
    Planner가 생성한 DAG가 실행 가능한지 Executor 호출 전에 검증한다.

[검증 항목]
    1) 각 step.function이 FUNCTION_REGISTRY에 존재하는지 (알 수 없는 함수 차단)
    2) $varname 참조가 선행 step의 output_var 중 하나와 일치하는지 (순환/미정의 참조 차단)
    3) 필수 필드(step, function, args, output_var)가 모두 존재하는지 (스키마 누락 차단)
    4) output_var 이름이 중복되지 않는지 (하류 참조 모호성 차단)

[왜 Executor와 분리하나]
    실행 전 정적 검증이 먼저 이뤄지면 실제 데이터 로딩·예측 모델 학습 같은
    비싼 작업에 도달하기 전에 계획 오류를 잡을 수 있다. 피드백 루프가 빠름.
"""

from __future__ import annotations

from typing import Any                                        # dict[str, Any] 용

from src.functions import FUNCTION_REGISTRY                   # 허용 함수 목록 참조


class PlanValidationError(Exception):
    """검증 실패 시 발생하는 커스텀 예외 — 일반 Exception과 구분 가능."""
    pass


def validate_plan(plan: dict[str, Any]) -> None:
    """Plan dict을 검증한다. 성공 시 None 반환, 실패 시 PlanValidationError 발생.

    [why raise vs return bool]
        raise로 설계한 이유: 호출자(Executor)가 try/except로 자연스럽게 분기 가능.
        bool 반환이면 매번 if not validate(...) 체크 필요 — 의도적으로 강제함.
    """

    # Plan 전체가 dict가 아니면 즉시 실패
    if not isinstance(plan, dict):
        raise PlanValidationError(f"Plan은 dict여야 합니다. 실제 타입: {type(plan).__name__}")

    # 최상위 필드 "dag" 존재 확인
    if "dag" not in plan:
        raise PlanValidationError("Plan에 'dag' 키가 없습니다.")

    dag = plan["dag"]
    if not isinstance(dag, list) or len(dag) == 0:
        raise PlanValidationError("'dag'는 비어있지 않은 리스트여야 합니다.")

    # output_var 누적 — 이미 본 출력명 기록해 $참조 검증에 사용
    seen_outputs: set[str] = set()

    # 각 step을 순회하며 검증
    for idx, step in enumerate(dag):
        # 필수 필드 존재 검증 — 빠진 것 먼저 빠르게 식별
        for required_key in ("step", "function", "args", "output_var"):
            if required_key not in step:
                raise PlanValidationError(
                    f"step {idx}에 '{required_key}' 키가 없습니다. step 내용: {step}"
                )

        # 함수 이름이 등록된 것 중 하나인지 확인
        fn_name = step["function"]
        if fn_name not in FUNCTION_REGISTRY:
            # 유효 목록을 에러 메시지에 포함 — 사용자가 오타 수정 용이
            allowed = ", ".join(sorted(FUNCTION_REGISTRY.keys()))
            raise PlanValidationError(
                f"step {idx} function='{fn_name}'은 등록되지 않았습니다. 허용: {allowed}"
            )

        # args의 $참조 검증 — 값이 문자열이면서 $로 시작하는 경우
        args = step["args"]
        if not isinstance(args, dict):
            raise PlanValidationError(f"step {idx} args는 dict여야 합니다.")

        for arg_key, arg_val in args.items():
            if isinstance(arg_val, str) and arg_val.startswith("$"):
                # $varname 에서 varname 부분 추출
                ref_name = arg_val[1:]

                # 선행 step에서 출력된 적 없으면 실패 — 미래 참조·오타 차단
                if ref_name not in seen_outputs:
                    raise PlanValidationError(
                        f"step {idx} args['{arg_key}']가 '{arg_val}'를 참조하지만 "
                        f"선행 step에서 해당 output_var가 생성되지 않았습니다. "
                        f"현재까지 생성된 변수: {sorted(seen_outputs)}"
                    )

        # output_var 중복 검사 — 같은 이름이 여러 step에서 생성되면 어느 걸 참조할지 모호
        out = step["output_var"]
        if not isinstance(out, str) or not out:
            raise PlanValidationError(f"step {idx} output_var는 비어있지 않은 문자열이어야 합니다.")
        if out in seen_outputs:
            raise PlanValidationError(f"step {idx} output_var='{out}' 가 중복됩니다.")

        # 이 step의 출력을 누적 — 다음 step들이 참조 가능
        seen_outputs.add(out)

    # 모든 검증 통과 — 명시적 return으로 가독성 확보
    return None
