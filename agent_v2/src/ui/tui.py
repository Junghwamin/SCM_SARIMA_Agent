"""
agent_v2/src/ui/tui.py — Rich 기반 터미널 UI

[목적]
    Claude Code 같은 시각 경험을 제공:
      - 입력 프롬프트 (you [N]>)
      - tool 실행 시각화 (🔧 plan_log_read(...))
      - thinking 인디케이터
      - Markdown 렌더링된 응답

[Rich 활용]
    - Console: 컬러 출력
    - Markdown: Markdown→ANSI 렌더링
    - Status: 회전 spinner ("Thinking...")
"""

from __future__ import annotations

from rich.console import Console                       # 메인 출력
from rich.markdown import Markdown                      # Markdown 렌더링
from rich.panel import Panel                            # 강조 박스
from rich.text import Text                              # 컬러 텍스트


class AgentTUI:
    """Orchestrator의 ProgressEvent를 화면에 시각화."""

    def __init__(self, console: Console | None = None) -> None:
        # Console 공유 가능 — 외부에서 주입하면 통합 UI 가능
        self.console = console or Console()

    # ─────────── 출력 헬퍼 ───────────

    def banner(self, title: str, subtitle: str = "") -> None:
        """세션 시작 배너 (Phase A→B 전환 안내 등에 활용)."""
        text = Text(title, style="bold cyan")
        if subtitle:
            text.append(f"\n{subtitle}", style="dim")
        self.console.print(Panel(text, border_style="cyan"))

    def user_prompt_label(self, turn: int) -> str:
        """입력 라벨 — Rich 마크업 포함된 문자열."""
        return f"[bold green]you [{turn}]>[/bold green] "

    def show_event(self, event) -> None:
        """Orchestrator의 ProgressEvent 한 건 화면에 표시."""

        kind = event.kind
        detail = event.detail

        if kind == "thinking":
            # Spinner 대신 한 줄 dim 표시 — 단순·안정적
            self.console.print(f"  [dim]🧠 {detail}[/dim]")
        elif kind == "tool_call":
            self.console.print(f"  [yellow]{detail}[/yellow]")
        elif kind == "tool_result":
            color = "red" if detail.startswith("[error]") else "green"
            # 결과 미리보기는 짧게 — 전체는 LLM이 이미 받음
            self.console.print(f"  [{color}]   ↳ {detail}[/{color}]")
        elif kind == "final":
            self.console.print(f"  [dim]✓ {detail}[/dim]")
        else:
            self.console.print(f"  [dim]{kind}: {detail}[/dim]")

    def show_response(self, markdown_text: str) -> None:
        """최종 모델 응답을 Markdown으로 렌더링."""
        self.console.print()                            # 보기 좋게 공백
        self.console.print(Markdown(markdown_text))
        self.console.print()

    def show_error(self, message: str) -> None:
        """에러를 빨간색으로 강조."""
        self.console.print(f"[red]✗ {message}[/red]")

    def show_info(self, message: str) -> None:
        """일반 안내 (작은 회색)."""
        self.console.print(f"[dim]{message}[/dim]")

    # ─────────── 입력 ───────────

    def ask(self, prompt: str) -> str:
        """사용자 입력 받기. EOFError/KeyboardInterrupt는 호출자가 처리."""
        return self.console.input(prompt).strip()
