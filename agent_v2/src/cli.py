"""
agent_v2/src/cli.py — agent_v2 단독 CLI (Phase B 대화 모드)

[실행 방법]
    cd code_v2
    python -m agent_v2.src.cli chat
    python -m agent_v2.src.cli chat --plan-context plan_c22_2026_03

[옵션]
    --plan-context PLAN_ID : 시작 시 해당 plan_id를 컨텍스트로 자동 주입
                              (Phase A 직후 자동 호출 시 'current' 사용)
"""

from __future__ import annotations

import sys                                             # 종료 코드
from pathlib import Path                                # .env 경로

# .env 자동 로드 — code_v2/.env 에서 ANTHROPIC_API_KEY 읽음
try:
    from dotenv import load_dotenv
    _CODE_V2_ROOT = Path(__file__).resolve().parent.parent.parent
    load_dotenv(_CODE_V2_ROOT / ".env")
except ImportError:
    pass

import typer                                           # CLI 프레임워크
from rich.console import Console

from agent_v2.src.orchestrator import Orchestrator
from agent_v2.src.ui.tui import AgentTUI


# Typer 앱 — 단일 chat 커맨드만 (Phase 1 범위)
app = typer.Typer(help="agent_v2 — Phase B 범용 대화 Agent")
_console = Console()


@app.command()
def chat(
    plan_context: str = typer.Option(
        None,
        "--plan-context",
        help="대화 시작 시 시스템 컨텍스트로 주입할 plan_id ('current'면 최신).",
    ),
) -> None:
    """대화형 모드 시작 — Claude tool calling 루프 반복."""

    tui = AgentTUI(console=_console)
    orch = Orchestrator()

    # 배너
    tui.banner(
        title="🤖 agent_v2 — Phase B 대화 모드",
        subtitle="격리: 로그·문서 읽기만 가능 · 종료: quit / exit / Ctrl+C",
    )
    tui.show_info(f"등록된 tools: {orch.registry.names()}")

    # ── plan_context 자동 주입 ──
    # 사용자가 --plan-context로 plan_id 전달했거나 'current' 지정 시
    # Orchestrator의 system_prompt에 "방금 실행된 plan의 요약" 추가
    if plan_context:
        ctx = _build_plan_context_addendum(orch, plan_context)
        if ctx:
            orch.add_context(ctx)
            tui.show_info(f"컨텍스트 주입됨: plan_context={plan_context}")

    # ── 대화 루프 ──
    turn = 0
    while True:
        turn += 1
        try:
            user_input = tui.ask(tui.user_prompt_label(turn))
        except (KeyboardInterrupt, EOFError):
            tui.show_info("대화 종료.")
            break

        if not user_input:
            turn -= 1                                  # 빈 입력은 카운트 안 함
            continue

        if user_input.lower() in {"quit", "exit", "bye", "종료", ":q"}:
            tui.show_info("대화 종료.")
            break

        try:
            response = orch.chat(user_input, on_progress=tui.show_event)
            tui.show_response(response)
        except Exception as e:
            tui.show_error(f"{type(e).__name__}: {e}")
            continue

    sys.exit(0)


def _build_plan_context_addendum(orch: Orchestrator, plan_id: str) -> str:
    """plan_id로 plan_log_read tool을 직접 호출해 system 추가 컨텍스트 생성."""

    # ToolRegistry로 tool 직접 호출 — Claude 우회해서 빠르게 컨텍스트만 뽑기
    result = orch.registry.dispatch("plan_log_read", {"plan_id": plan_id, "section": "summary"})
    if result.is_error:
        return ""

    return (
        "[이번 세션 컨텍스트]\n"
        f"방금 또는 직전에 Phase A에서 실행된 Plan 요약은 다음과 같다:\n"
        f"```json\n{result.content}\n```\n"
        "사용자가 '방금 결과', '권고', '근거' 등을 묻거든 plan_log_read tool을 사용해 "
        "해당 plan_id의 상세 정보를 가져오라."
    )


if __name__ == "__main__":
    app()
