"""
agent_v2/src/tools/capability.py — Phase 1(탐색) 메타데이터 tool 2개

[역할]
    Phase 1에서 LLM이 실제 데이터·계산을 건드리지 않고, 사용자 의도에 맞는
    SCM 함수를 안내하도록 돕는다. 모든 정보는 code_v2 의 FUNCTION_REGISTRY를
    런타임에 inspect 해서 자동 추출 — 수기 카탈로그 없음, docstring drift 없음.

[격리 보장]
    - capability_list     : 등록된 함수 이름 + 한 줄 요약만
    - capability_describe : 특정 함수의 전체 docstring + 입력 필드 스펙만
    두 tool 모두 실제 함수 호출·파일 I/O 없음. Phase 1의 "읽기 전용 메타 레이어" 원칙.
"""

from __future__ import annotations

import inspect                                           # docstring, signature 추출
import json                                              # LLM 에 구조화된 JSON 전달
import typing                                            # PEP 563 annotation 해석
from typing import Any, ClassVar

from pydantic import BaseModel                            # 입력 모델 식별

from agent_v2.src.tools.base import Tool, ToolResult


# ─────────── 내부 유틸 ───────────

def _load_registry() -> dict[str, Any]:
    """code_v2 의 FUNCTION_REGISTRY 지연 import.

    지연 import 이유: agent_v2 가 단독으로 import 될 때(예: 테스트)
    code_v2 모듈이 아직 준비 안 된 경우에도 base/registry 는 읽히게 하려 함.
    """
    from src.functions import FUNCTION_REGISTRY            # noqa: WPS433 — 지연 import 의도
    return FUNCTION_REGISTRY


def _first_nonempty_line(text: str) -> str:
    """docstring 의 첫 의미 있는 줄 — 카탈로그 요약에 사용."""
    for ln in text.splitlines():
        if ln.strip():
            return ln.strip()
    return "(설명 없음)"


def _input_fields(fn) -> list[dict[str, Any]]:
    """함수의 첫 파라미터(Pydantic 입력 모델)의 필드 스펙 목록 추출.

    executor.py 의 _get_input_model_class 와 같은 규약 — 모든 Layer 2 함수는
    '단일 Pydantic 입력 모델'을 받는다는 프로젝트 컨벤션에 의존.
    """
    sig = inspect.signature(fn)
    first_name = next(iter(sig.parameters.keys()))
    hints = typing.get_type_hints(fn)
    cls = hints.get(first_name)
    if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
        return []
    fields: list[dict[str, Any]] = []
    for name, info in cls.model_fields.items():
        fields.append({
            "name": name,
            "type": str(info.annotation),
            "required": info.is_required(),
            "default": None if info.is_required() else repr(info.default),
            "description": info.description or "",
        })
    return fields


# ─────────── Tool 1: capability_list ───────────

class CapabilityListTool(Tool):
    """Phase 1 — 사용 가능한 SCM 함수 전체 카탈로그."""

    name: ClassVar[str] = "capability_list"

    description: ClassVar[str] = (
        "Phase 1(탐색) 전용. 현재 프로젝트에서 사용 가능한 모든 SCM 함수의 이름과 "
        "한 줄 요약 카탈로그를 반환한다. 사용자가 '뭘 할 수 있어?', '어떤 도구가 있어?' "
        "같은 광범위한 질문을 하거나 의도가 모호할 때 먼저 호출해 전체 그림을 파악하라."
    )

    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def run(self, **_kwargs: Any) -> ToolResult:
        reg = _load_registry()
        items = [
            {
                "name": name,
                "summary": _first_nonempty_line(inspect.getdoc(fn) or ""),
            }
            for name, fn in reg.items()
        ]
        payload = {"count": len(items), "tools": items}
        return self.ok(json.dumps(payload, ensure_ascii=False, indent=2))


# ─────────── Tool 2: capability_describe ───────────

class CapabilityDescribeTool(Tool):
    """Phase 1 — 특정 SCM 함수의 상세 설명 조회."""

    name: ClassVar[str] = "capability_describe"

    description: ClassVar[str] = (
        "Phase 1(탐색) 전용. 지정한 SCM 함수의 전체 docstring 과 입력 필드 스펙을 "
        "반환한다. 사용자가 특정 함수에 대해 질문(예: 'f_demand 가 뭐야?')했거나, "
        "Phase 2로 넘어가기 전 어떤 입력이 필요한지 확인해야 할 때 호출하라."
    )

    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "함수 이름 (예: 'f_demand', 'f_capacity', 'f_min_production')",
            },
        },
        "required": ["name"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        fn_name = kwargs.get("name", "").strip()
        if not fn_name:
            return self.fail("'name' 인자가 비어있습니다.")

        reg = _load_registry()
        fn = reg.get(fn_name)
        if fn is None:
            return self.fail(
                f"함수 '{fn_name}' 없음. 사용 가능한 이름: {list(reg.keys())}"
            )

        payload = {
            "name": fn_name,
            "docstring": inspect.getdoc(fn) or "(docstring 없음)",
            "input_fields": _input_fields(fn),
        }
        return self.ok(json.dumps(payload, ensure_ascii=False, indent=2))
