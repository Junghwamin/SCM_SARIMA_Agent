"""
agent_v2/src/tools/base.py — Tool 추상 베이스 · 결과 타입

[설계 이유]
    Anthropic Claude의 tool use API는 다음 3가지를 요구한다:
      1) tool name (문자열 식별자)
      2) tool description (LLM이 언제 쓸지 판단하는 근거)
      3) input_schema (JSON Schema — 인자 검증)

    본 추상화는 이 3가지를 Python 클래스 1개에 모으고,
    실제 실행 로직(run)까지 포함시켜 "선언 + 실행"이 함께 움직이게 한다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod                    # 추상 베이스 클래스
from dataclasses import dataclass                       # 가벼운 결과 타입
from typing import Any, ClassVar                         # 클래스 레벨 속성 힌트


@dataclass
class ToolResult:
    """Tool 실행 결과.

    [필드]
        content   : LLM에게 돌려줄 문자열 (결과·에러 메시지). 필수.
        is_error  : 실행 실패 여부. Anthropic API의 tool_result 블록의 is_error에 매핑.
        metadata  : UI 표시·감사 로그에 쓰일 부가 정보. Claude에겐 전달 안 됨.
    """

    content: str
    is_error: bool = False
    metadata: dict[str, Any] | None = None


class Tool(ABC):
    """모든 tool의 추상 베이스.

    서브클래스는 다음 세 항목을 정의해야 한다:
      - name (ClassVar[str]): tool 식별자. Claude 호출 시 이 이름 사용.
      - description (ClassVar[str]): "언제 이 tool을 쓰는지" LLM용 설명.
      - input_schema (ClassVar[dict]): JSON Schema 형태의 인자 스펙.
      - run(**kwargs): 실제 실행 로직. ToolResult 반환.
    """

    # 클래스 레벨 상수 — 서브클래스가 반드시 override
    name: ClassVar[str]
    description: ClassVar[str]
    input_schema: ClassVar[dict[str, Any]]

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """실제 tool 로직. input_schema 에 맞는 kwargs를 받아 ToolResult 반환."""
        ...

    # ─────────── 편의 메서드 ───────────

    @classmethod
    def to_anthropic_schema(cls) -> dict[str, Any]:
        """Anthropic Messages API의 tools 배열에 넣을 dict 형태로 변환.

        API 규격:
            {"name": str, "description": str, "input_schema": {...}}
        """
        return {
            "name": cls.name,
            "description": cls.description,
            "input_schema": cls.input_schema,
        }

    def ok(self, content: str, **meta: Any) -> ToolResult:
        """성공 결과 생성 헬퍼."""
        return ToolResult(content=content, is_error=False, metadata=meta or None)

    def fail(self, content: str, **meta: Any) -> ToolResult:
        """실패 결과 생성 헬퍼. is_error=True로 LLM이 재시도·대안 선택하게 유도."""
        return ToolResult(content=content, is_error=True, metadata=meta or None)
