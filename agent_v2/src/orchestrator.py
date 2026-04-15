"""
agent_v2/src/orchestrator.py — 메인 Agent 루프 (Tool calling)

[역할]
    사용자 발화를 받아 Claude와 대화하고, 모델이 tool을 호출하면 ToolRegistry로
    실행하여 결과를 다시 모델에 피드백한다. 모델이 더 이상 tool 없이 텍스트로
    답하면 그 응답을 반환한다.

[Tool Calling 루프 표준 구조]
    while iter < MAX:
        response = client.messages.create(tools=schemas, messages=history)
        if response.stop_reason == "end_turn": → 최종 텍스트 반환
        if response.stop_reason == "tool_use":
            for tool_use_block in response.content:
                result = registry.dispatch(name, args)
                history.append({"role": "user", tool_result block})
            continue

[감사 추적]
    각 tool 호출의 (이름, 인자, 결과 요약, 시각)을 turn_log에 누적한다.
    이 로그는 Phase B의 'agent_v2/data/memory/session/{session_id}.jsonl'에 영속화 (Phase 4).
"""

from __future__ import annotations

import os                                              # API 키 환경변수
from dataclasses import dataclass, field                # 가벼운 데이터 컨테이너
from datetime import datetime                           # 시각 기록
from typing import Any, Callable                         # 콜백 타입

from agent_v2.src.config import (
    DEFAULT_MODEL,
    MAX_TOOL_ITER,
    MAX_OUTPUT_TOKENS_DIALOGUE,
)
from agent_v2.src.tools.registry import ToolRegistry


# ════════════════════════════════════════════════════════════════
# 진행 상황 콜백 — TUI가 "🔧 tool 실행 중..." 표시할 때 사용
# ════════════════════════════════════════════════════════════════

@dataclass
class ProgressEvent:
    """Orchestrator → UI 로 전달되는 진행 이벤트."""
    kind: str                                          # "thinking" | "tool_call" | "tool_result" | "final"
    detail: str                                        # 사람이 읽을 메시지
    data: dict[str, Any] = field(default_factory=dict)  # 추가 메타 (tool 이름 등)


# 콜백 시그니처 — UI에서 ProgressEvent 받아 화면 갱신
ProgressCallback = Callable[[ProgressEvent], None]


def _no_op_progress(_e: ProgressEvent) -> None:
    """기본 콜백 — 아무것도 안 함. UI 없이 사용 시 default."""
    pass


# ════════════════════════════════════════════════════════════════
# Orchestrator
# ════════════════════════════════════════════════════════════════

DEFAULT_SYSTEM_PROMPT = """당신은 한국 제조업 SCM 연구 보조 Agent다.

[역할]
- 사용자가 Phase A(SCM 함수 파이프라인) 결과를 해석·확장·인용하도록 돕는다
- 일반 대화도 가능하나, SCM/연구 문맥을 우선시한다
- 새로운 SCM 계산이 필요하면 '재실행은 Phase A 영역입니다. code_v2 CLI에서 새 질의를 보내주세요'라고 안내

[Tool 사용 원칙]
- 사용자가 '방금 결과', '예측 수치', '권고 근거' 등을 묻거나 과거 plan_id를 명시하면
  plan_log_read 를 호출해 정확한 수치를 가져온다
- tool 결과를 받으면 그 수치를 그대로 인용하고, 임의로 재계산하지 않는다
- 답변에 '근거: plan_xxx (step N의 output_var)' 형태로 출처를 명시한다

[안전]
- 격리 정책상 SCM 함수 직접 호출은 불가하다
- 사용자의 요청이 격리 위반(예: '지금 f_demand 다시 돌려줘')이면 정중히 거절하고 대안 안내
"""


class Orchestrator:
    """Claude tool calling 루프 실행자."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        model: str = DEFAULT_MODEL,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        # tool 모음 — 미지정 시 기본 registry (plan_log_read 1개)
        self.registry = registry or ToolRegistry()
        self.model = model
        self.system_prompt = system_prompt

        # 환경변수에서 키 로드 — 없으면 후속 호출에서 명확한 에러
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")

        # Anthropic 클라이언트는 지연 생성 — 키 없는 환경에서 모듈 import 자체는 가능
        self._client: Any | None = None

        # 대화 히스토리 — 세션 동안 누적. 다음 턴 컨텍스트로 사용.
        self.history: list[dict[str, Any]] = []

    # ─────────── 클라이언트 ───────────

    def _get_client(self):
        """Anthropic 클라이언트 lazy 초기화."""
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY가 설정되지 않았습니다. "
                "code_v2/.env 파일을 확인하세요."
            )
        from anthropic import Anthropic
        self._client = Anthropic(api_key=self.api_key)
        return self._client

    # ─────────── 메인 API ───────────

    def chat(self, user_message: str, on_progress: ProgressCallback = _no_op_progress) -> str:
        """한 턴 대화. 사용자 메시지를 받아 최종 텍스트 응답 반환.

        [내부 동작]
            1. 사용자 메시지를 history에 push
            2. tool calling 루프 진입 (max MAX_TOOL_ITER회)
            3. 각 turn 마다 on_progress 콜백 호출 (UI 업데이트)
            4. 최종 텍스트를 history에 push 후 반환
        """

        client = self._get_client()

        # 사용자 메시지 — Anthropic content 블록 형식
        self.history.append({"role": "user", "content": user_message})

        # System 블록 (caching 적용) — 5분 TTL로 비용 절감
        system_blocks = [
            {
                "type": "text",
                "text": self.system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]

        # tool 스키마 — 매 호출마다 동일 (등록은 init 시점 고정)
        tools_schema = self.registry.anthropic_schemas()

        final_text = ""

        # ── Tool calling 루프 ──
        for iteration in range(MAX_TOOL_ITER):
            # "Thinking" 진행 알림
            on_progress(ProgressEvent(
                kind="thinking",
                detail=f"Claude 호출 ({iteration + 1}/{MAX_TOOL_ITER})...",
            ))

            response = client.messages.create(
                model=self.model,
                # config.MAX_OUTPUT_TOKENS_DIALOGUE 로 중앙 관리 — 보고서급 장문 답변 절단 방지.
                # Haiku 4.5 상한 8192, 현재 기본 4096. 바꾸려면 agent_v2/src/config.py 수정.
                max_tokens=MAX_OUTPUT_TOKENS_DIALOGUE,
                system=system_blocks,
                tools=tools_schema,
                messages=self.history,
            )

            # ── 응답 분석 ──
            stop_reason = getattr(response, "stop_reason", None)

            # assistant 메시지를 history에 보존 (다음 턴 컨텍스트)
            # Anthropic 규약: tool 호출 응답도 그대로 assistant content로 추가
            assistant_content = self._serialize_response_content(response)
            self.history.append({"role": "assistant", "content": assistant_content})

            if stop_reason == "tool_use":
                # tool_use 블록 추출 → 각각 실행 → tool_result로 회신
                tool_results: list[dict[str, Any]] = []
                for block in response.content:
                    block_type = getattr(block, "type", None)
                    if block_type != "tool_use":
                        continue
                    name = getattr(block, "name", "")
                    args = getattr(block, "input", {}) or {}
                    tool_use_id = getattr(block, "id", "")

                    on_progress(ProgressEvent(
                        kind="tool_call",
                        detail=f"🔧 {name}({self._format_args(args)})",
                        data={"name": name, "args": args},
                    ))

                    result = self.registry.dispatch(name, args)

                    on_progress(ProgressEvent(
                        kind="tool_result",
                        detail=("[error] " if result.is_error else "[ok] ")
                                + result.content[:120],
                        data={"name": name, "is_error": result.is_error},
                    ))

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": result.content,
                        "is_error": result.is_error,
                    })

                # 사용자 역할로 tool_result 묶음을 다시 history에 push
                # (Anthropic 규약: tool_result는 user 메시지로 보냄)
                self.history.append({"role": "user", "content": tool_results})

                # 다음 iteration으로 — 모델이 결과 보고 최종 응답 생성
                continue

            elif stop_reason in ("end_turn", "stop_sequence", "max_tokens"):
                # 최종 텍스트 추출
                for block in response.content:
                    block_type = getattr(block, "type", None)
                    if block_type == "text":
                        final_text += getattr(block, "text", "")
                on_progress(ProgressEvent(kind="final", detail="응답 완료"))
                return final_text or "(빈 응답)"

            else:
                # 알 수 없는 stop_reason — 안전 종료
                on_progress(ProgressEvent(
                    kind="final",
                    detail=f"예기치 못한 stop_reason={stop_reason}",
                ))
                return final_text or f"(stop_reason={stop_reason})"

        # 루프 상한 초과 — tool 호출이 끝없이 반복된 경우
        on_progress(ProgressEvent(
            kind="final",
            detail=f"MAX_TOOL_ITER({MAX_TOOL_ITER}) 도달, 루프 강제 종료",
        ))
        return final_text or "[경고] tool 호출이 한도를 넘었습니다. 질의를 단순화해 주세요."

    # ─────────── 보조 ───────────

    def _serialize_response_content(self, response: Any) -> list[dict[str, Any]]:
        """Anthropic 응답의 content 블록들을 history에 저장 가능한 dict 리스트로."""

        result: list[dict[str, Any]] = []
        for block in response.content:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                result.append({"type": "text", "text": getattr(block, "text", "")})
            elif block_type == "tool_use":
                result.append({
                    "type": "tool_use",
                    "id": getattr(block, "id", ""),
                    "name": getattr(block, "name", ""),
                    "input": getattr(block, "input", {}) or {},
                })
            # 기타 블록 타입(예: thinking)은 본 Phase에서 무시
        return result

    def _format_args(self, args: dict[str, Any], maxlen: int = 60) -> str:
        """tool 호출 인자를 짧은 문자열로 — UI 출력용."""
        s = ", ".join(f"{k}={v!r}" for k, v in args.items())
        return s[:maxlen] + ("..." if len(s) > maxlen else "")

    # ─────────── 세션 관리 ───────────

    def reset(self) -> None:
        """대화 히스토리 초기화 — 새 세션 시작 시."""
        self.history = []

    def add_context(self, system_addendum: str) -> None:
        """system_prompt에 추가 컨텍스트 부착 (예: Phase A 결과 요약 주입)."""
        self.system_prompt = self.system_prompt + "\n\n" + system_addendum
        # 캐시 무효화를 위해 client 재생성 (다음 호출부터 새 system 적용)
        self._client = None
