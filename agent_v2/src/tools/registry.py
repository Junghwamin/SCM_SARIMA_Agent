"""
agent_v2/src/tools/registry.py — Tool 등록·조회 중앙 관리자

[역할]
    Orchestrator가 사용 가능한 모든 tool을 하나의 객체로 묶어 제공한다.
    Anthropic API 호출 시 schema 리스트, tool 호출 시 run() 디스패치를 담당.

[설계 포인트]
    - Tool 추가/제거가 한 곳에서 통제됨 (의존성 명확)
    - Phase 1엔 plan_log_read만, Phase 3 이후 rag_query/memory_*/file_read 추가 예정
"""

from __future__ import annotations

from typing import Any                                     # 유연한 인자 dict

from agent_v2.src.tools.base import Tool, ToolResult
from agent_v2.src.tools.plan_log_read import PlanLogReadTool


class ToolRegistry:
    """이름 → Tool 인스턴스 매핑.

    [사용 패턴]
        registry = ToolRegistry()                          # 기본(phase3) tool 자동 등록
        registry = ToolRegistry(mode="phase1")             # 탐색 단계 — 메타데이터 tool만
        schemas = registry.anthropic_schemas()             # API 호출 시 tools=[...]
        result = registry.dispatch("plan_log_read", {...}) # tool_use 응답 시 실행

    [mode별 기본 tool]
        phase1 : capability_list, capability_describe       — 메타데이터 read-only
        phase3 : plan_log_read                              — Phase 2 결과 해석
    """

    def __init__(self, mode: str = "phase3") -> None:
        # 단일 dict로 관리 — 이름 기반 조회 O(1)
        self._tools: dict[str, Tool] = {}
        self.mode = mode
        self._register_defaults(mode)

    # ─────────── 등록 ───────────

    def register(self, tool: Tool) -> None:
        """런타임에 tool 추가. Phase 3 이후 RAG/Memory tool 동적 추가에 사용."""
        if tool.name in self._tools:
            raise ValueError(f"중복된 tool 이름: {tool.name}")
        self._tools[tool.name] = tool

    def _register_defaults(self, mode: str) -> None:
        """mode에 따른 기본 tool 세트 등록.

        Phase 1(탐색)은 실제 데이터를 절대 읽지 않도록 capability_* 만 허용한다.
        Phase 3(해석)은 Phase 2 실행 로그를 읽기 위해 plan_log_read 만 허용한다.
        이 화이트리스트가 '읽기 전용' 격리를 구현하는 유일한 지점이다.
        """
        if mode == "phase1":
            # 지연 import — capability.py 는 code_v2/src/functions 에 의존
            from agent_v2.src.tools.capability import (
                CapabilityListTool,
                CapabilityDescribeTool,
            )
            self.register(CapabilityListTool())
            self.register(CapabilityDescribeTool())
        else:
            # phase3 기본값 — 기존 동작 유지
            self.register(PlanLogReadTool())

    # ─────────── 조회 ───────────

    def names(self) -> list[str]:
        """등록된 tool 이름 목록 (UI 표시·디버깅용)."""
        return sorted(self._tools.keys())

    def get(self, name: str) -> Tool | None:
        """이름으로 tool 인스턴스 조회. 없으면 None."""
        return self._tools.get(name)

    def anthropic_schemas(self) -> list[dict[str, Any]]:
        """Anthropic Messages API의 `tools` 파라미터에 그대로 넘길 리스트."""
        return [t.to_anthropic_schema() for t in self._tools.values()]

    # ─────────── 디스패치 ───────────

    def dispatch(self, name: str, args: dict[str, Any]) -> ToolResult:
        """tool 이름과 인자를 받아 실행. 미등록 tool은 명확한 에러 반환."""

        tool = self.get(name)
        if tool is None:
            return ToolResult(
                content=f"[에러] 등록되지 않은 tool: '{name}'. 사용 가능: {self.names()}",
                is_error=True,
            )

        # 실행 중 예외도 ToolResult로 감싸서 — Orchestrator 루프가 끊기지 않게
        try:
            return tool.run(**args)
        except Exception as e:
            return ToolResult(
                content=f"[tool 실행 예외] {type(e).__name__}: {e}",
                is_error=True,
            )
