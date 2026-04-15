"""
src/agent/executor.py — Plan Executor (Layer 3)

[역할]
    검증 통과한 Plan DAG를 실제로 실행한다. 각 step의 함수를 호출하고,
    $varname 참조를 실제 업스트림 결과 객체로 치환한다.

[감사 추적]
    모든 step의 입력·출력·시각을 `logs/plans/{plan_id}.json` 에 영속화한다.
    이 로그가 논문 §3의 "계획을 명시적 산출물로 기록" 주장의 실물 근거.

[순차 실행 vs 병렬]
    본 구현은 순차 실행만 지원. Layer 2 함수 5개의 DAG는 깊이가 얕아 병렬 이득이 크지 않음.
    대규모 확장 시 asyncio 또는 concurrent.futures로 대체 가능 (향후 과제).
"""

from __future__ import annotations

import inspect                                       # 함수 시그니처에서 파라미터 이름 조사
import typing                                        # get_type_hints — PEP 563 문자열 annotation을 실제 클래스로 해석
import json                                          # 실행 로그 JSON 직렬화
from datetime import datetime                         # step 시작·종료 시각
from pathlib import Path                              # 로그 파일 경로
from typing import Any                                # 유연한 args dict 표현

from pydantic import BaseModel                        # 업스트림 결과의 Pydantic 직렬화

from src.functions import FUNCTION_REGISTRY           # 함수 이름 → callable 매핑
from src.paths import LOGS_PLANS_DIR, ensure_dir      # 감사 로그 경로


class PlanExecutionError(Exception):
    """실행 중 예외를 덮어쓰기 위한 커스텀 타입."""
    pass


def execute_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Plan DAG를 실행하고 모든 중간 결과 + 최종 결과를 반환.

    Returns:
        {
          "plan_id": str,
          "outputs": {output_var: <function result object>, ...},
          "log_path": str,
        }
    """

    # 감사 로그용 타임스탬프 — ISO 8601 표준 포맷
    started_at = datetime.now().isoformat()

    # 각 output_var의 결과를 누적할 dict — step 간 데이터 전달의 핵심 저장소
    outputs: dict[str, Any] = {}

    # step별 실행 상세 로그 — 감사 추적용
    step_logs: list[dict[str, Any]] = []

    # DAG 순회 — Validator가 이미 구조 검증을 완료했으므로 안심하고 실행
    for step in plan["dag"]:
        step_num = step["step"]
        fn_name = step["function"]
        raw_args = step["args"]
        out_name = step["output_var"]

        step_started = datetime.now().isoformat()

        # 실제 함수 객체를 registry에서 조회
        fn = FUNCTION_REGISTRY[fn_name]

        # 1) $varname 참조를 실제 객체로 치환
        resolved_args = _resolve_refs(raw_args, outputs)

        # 2) 함수의 첫 파라미터는 Pydantic 입력 모델이므로, dict를 해당 모델 인스턴스로 포장
        # 각 함수는 단일 인자를 받는 통일된 시그니처 (예: f_demand(inp: DemandInput))
        input_model_cls = _get_input_model_class(fn)

        try:
            input_obj = input_model_cls(**resolved_args)
        except Exception as e:
            # Pydantic ValidationError 등을 잡아 의미있는 메시지로 감싸기
            raise PlanExecutionError(
                f"step {step_num} ({fn_name}) 입력 검증 실패: {e}"
            ) from e

        # 3) 실제 함수 호출
        try:
            result = fn(input_obj)
        except Exception as e:
            # 함수 내부 오류도 명확히 래핑 — 어느 step에서 터졌는지 로그에 남김
            raise PlanExecutionError(
                f"step {step_num} ({fn_name}) 실행 중 오류: {e}"
            ) from e

        step_finished = datetime.now().isoformat()

        # 4) 결과 저장 — 다음 step이 $out_name으로 참조 가능
        outputs[out_name] = result

        # 5) 로그 기록 — Pydantic 모델은 model_dump()로 순수 dict 변환
        step_logs.append({
            "step": step_num,
            "function": fn_name,
            "output_var": out_name,
            "started_at": step_started,
            "finished_at": step_finished,
            "status": "ok",
            # 결과 전체를 로그에 저장 — 재현성·디버깅에 중요
            "output_sample": _serialize(result),
        })

    finished_at = datetime.now().isoformat()

    # 전체 실행 로그 파일로 저장 — 감사 추적 원본
    # 로그 파일명은 plan_id 기반 — 충돌 없음 보장
    ensure_dir(LOGS_PLANS_DIR)
    log_path = LOGS_PLANS_DIR / f"{plan['plan_id']}.json"

    log_record = {
        "plan_id": plan["plan_id"],
        "user_query": plan.get("user_query", ""),
        "planner": plan.get("planner", "unknown"),
        "started_at": started_at,
        "finished_at": finished_at,
        "steps": step_logs,
    }

    # JSON 직렬화 — ensure_ascii=False로 한글 그대로, indent=2로 가독성 확보
    log_path.write_text(
        json.dumps(log_record, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    # Executor의 최종 반환 — CLI/테스트가 사용
    return {
        "plan_id": plan["plan_id"],
        "outputs": outputs,
        "log_path": str(log_path),
    }


# ════════════════════════════════════════════════════════════════
# 내부 유틸
# ════════════════════════════════════════════════════════════════

def _resolve_refs(args: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
    """args 내 $varname 참조를 실제 결과 객체로 치환한 새 dict 반환."""

    # 원본 args를 훼손하지 않기 위해 새 dict 생성 — 순수 함수 스타일
    resolved = {}

    for k, v in args.items():
        # 문자열이면서 $ 로 시작하는 값만 참조 해석 대상
        if isinstance(v, str) and v.startswith("$"):
            ref_name = v[1:]
            # Validator가 이미 존재를 확인했지만 방어적으로 재확인
            if ref_name not in outputs:
                raise PlanExecutionError(f"참조 '{v}'가 outputs에 없습니다.")
            resolved[k] = outputs[ref_name]
        else:
            # 일반 값은 그대로 전달
            resolved[k] = v

    return resolved


def _get_input_model_class(fn) -> type[BaseModel]:
    """함수의 첫 파라미터 타입(Pydantic 모델 클래스)을 추출.

    예: f_demand(inp: DemandInput) → DemandInput 클래스 반환

    [PEP 563 주의]
        모듈에 `from __future__ import annotations`가 있으면 annotation은 '문자열' 형태로
        저장된다 (예: 'DemandInput'). 이를 실제 클래스로 해석하려면 get_type_hints()를
        쓰거나 eval 해야 한다. get_type_hints는 모듈 네임스페이스를 참조해 안전하게 해석.
    """

    # inspect.signature로 파라미터 이름 얻음
    sig = inspect.signature(fn)

    # 첫 파라미터 이름 추출 (본 프로젝트 규약: 단일 입력)
    first_param_name = next(iter(sig.parameters.keys()))

    # get_type_hints: 모듈 전역 네임스페이스를 참조하며 문자열 annotation을 실제 클래스로 변환
    # include_extras=False(기본): Annotated[X, meta] 는 X만 추출
    hints = typing.get_type_hints(fn)

    # 해당 파라미터의 클래스 조회
    model_cls = hints.get(first_param_name)

    # 방어: annotation이 BaseModel 서브클래스여야 함
    if model_cls is None:
        raise PlanExecutionError(
            f"함수 {fn.__name__}의 첫 파라미터 '{first_param_name}'에 타입 annotation이 없습니다."
        )
    if not (isinstance(model_cls, type) and issubclass(model_cls, BaseModel)):
        raise PlanExecutionError(
            f"함수 {fn.__name__}의 첫 파라미터 타입이 Pydantic 모델이 아닙니다: {model_cls}"
        )

    return model_cls


def _serialize(result: Any) -> Any:
    """결과를 JSON-직렬화 가능한 형태로 변환 (로그 저장용)."""

    # Pydantic 모델이면 model_dump() — 중첩된 모델도 재귀적으로 dict화
    if isinstance(result, BaseModel):
        return result.model_dump()

    # 이미 dict/list 등이면 그대로 반환
    return result
