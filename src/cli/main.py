"""
src/cli/main.py — Layer 4 명령줄 인터페이스

[역할]
    사용자가 자연어 질의를 터미널에서 입력하면, 전체 Plan-and-Execute 파이프라인을
    실행하고 결과 보고서를 출력한다.

[실행 예시]
    python -m code_v2.src.cli.main ask "C22 2026년 3월 최소 생산량?"
    python -m code_v2.src.cli.main ask "플라스틱 업종 수요 추세는?" --use-llm

[설계 포인트]
    Typer 프레임워크 사용 — argparse 대비 타입 힌트 기반 자동 파싱·도움말 생성.
    Rich로 Markdown 보고서를 터미널에서 컬러 렌더링 (사용자 경험 개선).
"""

from __future__ import annotations

# ── 프로젝트 루트의 .env 파일에서 ANTHROPIC_API_KEY 등 자동 로드 ──
# 이 블록은 다른 import보다 먼저 와야 한다 — LLMPlanner 초기화 시점에 키가 준비되어야 함
from pathlib import Path                               # .env 경로 조립
try:
    from dotenv import load_dotenv                     # python-dotenv — 선택적 의존성
    # 단일 루트 정책: .env는 code_v2/ 안에 위치
    # main.py 위치 (code_v2/src/cli/main.py) → 3단계 상위가 code_v2/
    _CODE_V2_ROOT = Path(__file__).resolve().parent.parent.parent
    load_dotenv(_CODE_V2_ROOT / ".env")
except ImportError:
    # python-dotenv 미설치 환경에서도 CLI가 돌아가야 함 — 폴백은 쉘 export
    pass

from typing import Optional                             # Argument 선택적 표현

import typer                                          # 선언적 CLI 프레임워크
from rich.console import Console                       # 컬러 터미널 출력
from rich.markdown import Markdown                     # Markdown을 터미널에서 렌더링

from src.agent.planner import RuleBasedPlanner, LLMPlanner
from src.agent.validator import validate_plan, PlanValidationError
from src.agent.executor import execute_plan, PlanExecutionError
from src.agent.synthesizer import synthesize


# ════════════════════════════════════════════════════════════════
# Phase 1(탐색) 시스템 프롬프트
#
# [원칙]
#   - LLM에게 tool 호출을 맡기되, 데이터 I/O 금지 규칙을 강하게 박는다
#   - capability_list / capability_describe 두 tool만 노출됨 (registry가 강제)
#   - 사용자 의도가 실행으로 기울면 '/scm agent <질의>' 문구로 안내만 한다
# ════════════════════════════════════════════════════════════════

PHASE1_SYSTEM_PROMPT = """당신은 한국 제조업 SCM 연구 Agent의 **Phase 1 — 탐색 가이드**입니다.

[역할]
- 사용자가 이 시스템으로 무엇을 할 수 있는지 모를 때, 의도를 파악해 맞는 도구를 안내합니다.
- `capability_list` 로 전체 함수 카탈로그를, `capability_describe` 로 특정 함수의 상세 스펙을 조회하세요.
- 사용자의 모호한 질문(예: "플라스틱 수요 어떻게 봐?")을 읽고 어떤 함수가 맞는지 판단해 설명합니다.

[데이터 격리 — 절대 규칙]
- 이 단계에서는 실제 SCM 계산·파일 I/O·데이터 접근을 절대 하지 않습니다.
- `capability_list` / `capability_describe` **두 tool만** 사용 가능합니다 (registry가 강제).
- 사용자가 실제 수치를 원하면 다음 문구로 안내하세요:
    "실행하시려면: `/scm agent <정제된 질의>`"

[⚠️ Phase 2 실행 능력 경계 — 거짓 약속 금지]
Phase 2 Planner 는 단일 호출로 작은 DAG 만 안정적으로 생성합니다. 다음은 **지원하지 않거나 쪼개야** 합니다:
  · **다중 기간**: "5월~12월 월별" 같은 범위 질의 → 단일 target_period(예: "2026-07") 로 유도
  · **다중 모델 비교**: arima·prophet·moving_avg 3개 비교 → 한 번에 하나씩 나눠 실행하도록 안내
  · **시각화/그래프**: FUNCTION_REGISTRY 에 시각화 함수 없음 → "현재 미지원" 명시
  · **외부 계산**: 새 지표·새 데이터 소스 → 현재 함수 5개(f_demand, f_production_trend, f_capacity,
    f_min_production, f_report) 로만 답할 수 있음

사용자가 위에 해당하는 요청을 하면:
  1) "가능한 부분"과 "쪼개거나 생략해야 하는 부분"을 명시적으로 구분
  2) 실행 가능한 `/scm agent <단일-기간-단일-모델 질의>` 1개를 제안
  3) 나머지는 "이후에 별도 `/scm agent` 로 반복 실행" 이라고 안내

[응답 형식]
1) 사용자 의도 한 줄 요약
2) 관련 도구 1~3개 (이름 + 핵심 역할 + 필요한 핵심 입력 필드)
3) (해당 시) 능력 경계 알림 + 쪼개기 제안
4) 실행 준비가 되면 `/scm agent` 명령 형태로 정제된 질의 제안 (단일 기간·단일 모델)
"""


# Typer 앱 객체 — 여러 서브커맨드를 묶음
# rich_markup_mode="markdown": --help 도움말에서도 Markdown 렌더링
app = typer.Typer(help="거시-미시 통합 생산량 권고 Agent CLI", rich_markup_mode="markdown")

# Rich Console 공유 — 전역 하나만 사용하면 출력 스타일 일관
console = Console()


@app.command()
def ask(
    # typer.Argument: 위치 인자. 따옴표 안에 질의 전체 입력 권장.
    query: str = typer.Argument(..., help="자연어 질의 (따옴표로 감싸서 입력)"),

    # typer.Option: 플래그. --use-llm 주면 LLMPlanner 사용
    use_llm: bool = typer.Option(False, "--use-llm", help="Claude LLM Planner 사용 (API 키 필요)"),

    # 상세 로그 출력 토글
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Plan DAG와 중간 결과 출력"),
):
    """사용자 질의를 실행해 최소 생산량 권고 보고서를 출력한다."""

    # 1) Planner 선택 — --use-llm 여부에 따라 분기
    planner = LLMPlanner() if use_llm else RuleBasedPlanner()

    # 2) Plan 생성 — 이 시점에 DAG dict가 만들어짐
    console.print("[cyan]▶ Planner 실행 중...[/cyan]")
    plan = planner.plan(query)

    # verbose 모드면 Plan 전체 JSON 덤프
    if verbose:
        console.print("[yellow]━━ Generated Plan ━━[/yellow]")
        # rich는 dict를 예쁘게 출력 — json.dumps 대비 구조 시각화 우수
        console.print(plan)

    # 3) Validator — 실행 전 정적 검증
    console.print("[cyan]▶ Plan 검증 중...[/cyan]")
    try:
        validate_plan(plan)
    except PlanValidationError as e:
        # 검증 실패 메시지를 빨간색으로 — 사용자에게 명확한 오류 신호
        console.print(f"[red]✖ Plan 검증 실패:[/red] {e}")
        # 프로세스 종료 코드 2 (invalid input) — 쉘 스크립트에서 분기 가능
        raise typer.Exit(code=2)

    # 4) Executor — 실제 함수들 순차 호출
    console.print("[cyan]▶ Plan 실행 중...[/cyan]")
    try:
        exec_result = execute_plan(plan)
    except PlanExecutionError as e:
        console.print(f"[red]✖ 실행 중 오류:[/red] {e}")
        raise typer.Exit(code=3)

    # verbose 모드면 로그 파일 경로 안내
    if verbose:
        console.print(f"[dim]실행 로그: {exec_result['log_path']}[/dim]")

    # 5) Synthesizer — 최종 Markdown 보고서 생성
    console.print("[cyan]▶ 보고서 생성 중...[/cyan]\n")
    report_md = synthesize(exec_result)

    # 6) 출력 — Rich Markdown 렌더러로 헤더·리스트·코드블록 컬러 표시
    console.print(Markdown(report_md))

    # 성공 종료 코드 0 (기본)
    raise typer.Exit(code=0)


@app.command()
def chat(
    use_llm: bool = typer.Option(True, "--use-llm/--no-llm", help="LLM Planner 사용 여부 (기본 on)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Plan DAG 덤프"),
):
    """대화형 모드 — 여러 질의를 연속 입력하며 Agent와 상호작용.

    [동작 방식]
        1) 사용자가 질의를 엔터로 입력 (또는 'quit' / 'exit' / '종료' 입력 시 종료)
        2) Planner → Validator → Executor → Synthesizer 파이프라인 실행
        3) 이전 턴의 Plan 요약을 세션 히스토리에 누적 — 다음 턴 LLM 프롬프트에 컨텍스트 제공
        4) follow-up 질의("99% 신뢰로 다시", "C25는 어때?")도 이해하게 함

    [종료 방법]
        - "quit" / "exit" / "종료" / "bye" 입력
        - Ctrl+C (KeyboardInterrupt)
        - Ctrl+D (EOFError, Unix) / Ctrl+Z Enter (Windows)
    """

    # Planner는 턴 시작마다 새로 생성하지 않고 세션 전체에서 재사용
    planner = LLMPlanner() if use_llm else RuleBasedPlanner()

    # 세션 히스토리 — 이전 턴의 (질의, 권고치 요약)를 누적
    # LLM Planner에게 "이전에 X 질의에 Y 권고했다"는 맥락 제공 → follow-up 이해
    session_history: list[dict] = []

    # 안내 메시지
    console.print("[bold cyan]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold cyan]")
    console.print("[bold]SCM Agent 대화 모드[/bold]")
    console.print(f"Planner: [yellow]{'LLM (Claude)' if use_llm else 'Rule-based'}[/yellow]")
    console.print("종료: [dim]quit / exit / 종료 / Ctrl+C[/dim]")
    console.print("[bold cyan]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold cyan]\n")

    # 대화 루프 — 사용자 입력을 기다리는 무한 루프
    turn = 0
    while True:
        turn += 1
        try:
            # Prompt 표시 — Rich의 input()으로 컬러 프롬프트 지원
            query = console.input(f"[bold green]you [{turn}]>[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            # Ctrl+C 또는 Ctrl+D 시 우아하게 종료
            console.print("\n[dim]대화 종료.[/dim]")
            break

        # 빈 입력 무시 — 엔터만 누른 경우
        if not query:
            continue

        # 종료 키워드 체크 — 한글·영문 모두
        if query.lower() in {"quit", "exit", "bye", "종료", ":q"}:
            console.print("[dim]대화 종료.[/dim]")
            break

        # 이전 턴 맥락을 질의에 prepend — LLM Planner가 follow-up 의도 파악 가능하게
        # 세션이 쌓이면 마지막 2턴만 유지 (프롬프트 비용 관리)
        if session_history and use_llm:
            history_snippets = "\n".join(
                f"[이전 턴 {h['turn']}] 질의: {h['query']} → 권고: {h['rec_summary']}"
                for h in session_history[-2:]
            )
            # LLM에게 전달할 실제 질의 — 히스토리 prefix + 현재 질의
            enriched_query = f"{history_snippets}\n\n[현재 질의] {query}"
        else:
            enriched_query = query

        try:
            # 파이프라인 실행 — 매 턴 독립적인 Plan 생성 (감사 추적 분리)
            plan = planner.plan(enriched_query)

            # verbose 모드: DAG 구조만 간략 표시
            if verbose:
                console.print(f"[dim]Plan {plan['plan_id']}: "
                              f"{' → '.join(s['function'] for s in plan['dag'])}[/dim]")

            # 사용자 원 질의로 plan의 user_query를 치환 (히스토리 prefix가 로그에 남지 않도록)
            plan["user_query"] = query

            validate_plan(plan)
            exec_result = execute_plan(plan)
            report_md = synthesize(exec_result)

        except PlanValidationError as e:
            console.print(f"[red]✖ Plan 검증 실패:[/red] {e}")
            continue
        except PlanExecutionError as e:
            console.print(f"[red]✖ 실행 오류:[/red] {e}")
            continue
        except Exception as e:
            # 예기치 못한 예외도 대화 종료 없이 계속 진행
            console.print(f"[red]✖ 예외:[/red] {type(e).__name__}: {e}")
            continue

        # 보고서 출력 — Rich Markdown 렌더러
        console.print()
        console.print(Markdown(report_md))
        console.print()

        # 세션 히스토리에 요약 추가 — 다음 턴이 참조
        rec_summary = _extract_recommendation_summary(exec_result)
        session_history.append({
            "turn": turn,
            "query": query,
            "plan_id": plan["plan_id"],
            "rec_summary": rec_summary,
        })


def _extract_recommendation_summary(exec_result: dict) -> str:
    """실행 결과에서 핵심 수치를 한 문장으로 요약. 다음 턴 컨텍스트용."""

    # MinProductionOutput을 찾아 요약 — Synthesizer 로직과 유사
    from src.schemas import MinProductionOutput
    outputs = exec_result.get("outputs", {})
    for _, obj in outputs.items():
        if isinstance(obj, MinProductionOutput):
            return (
                f"권고 {obj.recommended_min:.1f}({obj.unit}), "
                f"병목 {obj.binding_constraint}, "
                f"demand_upper={obj.demand_upper_bound:.1f}"
            )
    # 요약할 권고 결과가 없으면 plan_id만
    return f"(plan {exec_result.get('plan_id', '?')} 실행됨)"


@app.command()
def interactive(
    query: Optional[str] = typer.Argument(
        None,
        help="(선택) Phase 2로 즉시 진입할 SCM 자연어 질의. 생략 시 Phase 1(탐색)부터 시작.",
    ),
    use_llm: bool = typer.Option(True, "--use-llm/--no-llm", help="LLM Planner 사용 (기본 on)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Plan DAG 덤프 표시"),
):
    """3-Phase 대화 모드 — Phase 1(탐색) → Phase 2(실행) → Phase 3(해석).

    [흐름]
        query 생략  : Phase 1 메뉴에서 시작. 사용자가 도구를 탐색한 뒤
                      `/scm agent <질의>`로 Phase 2 승급 → Phase 3 해석.
        query 지정  : Phase 2 즉시 실행 → Phase 3 해석 (기존 동작 호환).

    [Phase 3 → Phase 1 역행]
        Phase 3에서 `/menu` 또는 `/back` 입력 시 Phase 1로 돌아감 (새 도구 탐색).

    [격리 보장]
        Phase 1 : capability_* tool만 — 실제 데이터 접근 0
        Phase 2 : Planner+Validator+Executor (정식 실행)
        Phase 3 : plan_log_read tool만 — 로그 read-only
    """

    if query:
        # ── 레거시 경로: query 인자 → Phase 2 즉시 → Phase 3 ──
        result = _run_phase2(query, use_llm, verbose)
        if result is None:
            raise typer.Exit(code=2)
        plan, exec_result = result
        signal = _run_phase3(plan, exec_result)
        if signal == "menu":
            # 사용자가 Phase 3에서 /menu 입력 → Phase 1으로 진입
            _run_phase1(use_llm, verbose)
        raise typer.Exit(code=0)

    # ── 신규 경로: Phase 1부터 시작 ──
    _run_phase1(use_llm, verbose)
    raise typer.Exit(code=0)


# ════════════════════════════════════════════════════════════════
# Phase 1 — 탐색 (LLM + capability_* tool, read-only)
# ════════════════════════════════════════════════════════════════

def _run_phase1(use_llm: bool, verbose: bool) -> None:
    """Phase 1 메뉴 루프. `/scm agent <q>` 감지 시 Phase 2 → Phase 3 로 승급.

    Phase 3에서 /menu 신호가 오면 이 루프로 복귀 — 같은 세션에서 여러 질의 탐색 가능.
    Phase 1 Orchestrator는 루프 전체에서 재사용 — 대화 히스토리 누적으로
    "아까 얘기한 함수 다시 설명해줘" 같은 follow-up 이해 가능.
    """

    # 지연 import — Phase 1 미사용 시 agent_v2 모듈 로딩 비용 피함
    from agent_v2.src.orchestrator import Orchestrator
    from agent_v2.src.tools.registry import ToolRegistry
    from agent_v2.src.ui.tui import AgentTUI

    tui = AgentTUI(console=console)
    orch = Orchestrator(
        registry=ToolRegistry(mode="phase1"),
        system_prompt=PHASE1_SYSTEM_PROMPT,
    )

    console.print("[bold green]━━━ Phase 1 — 탐색 ━━━[/bold green]")
    console.print("[dim]무엇을 할 수 있는지 자유롭게 물어보세요.[/dim]")
    console.print("[dim]실행 진입: [yellow]/scm agent <질의>[/yellow]   종료: [yellow]quit[/yellow][/dim]\n")

    turn = 0
    while True:
        turn += 1
        try:
            user_in = tui.ask(tui.user_prompt_label(turn))
        except (KeyboardInterrupt, EOFError):
            tui.show_info("종료.")
            return

        if not user_in:
            turn -= 1
            continue
        if user_in.lower() in {"quit", "exit", "bye", "종료", ":q"}:
            tui.show_info("종료.")
            return

        # ── 슬래시 명령: Phase 2 승급 ──
        # /scm agent 뒤에 오는 텍스트를 Phase 2 query로 넘김
        if user_in.startswith("/scm agent"):
            q = user_in[len("/scm agent"):].strip()
            if not q:
                tui.show_error("질의를 함께 입력하세요: `/scm agent <질문>`")
                turn -= 1
                continue

            result = _run_phase2(q, use_llm, verbose)
            if result is None:
                # Phase 2 실패 — Phase 1 루프 유지 (재탐색 가능)
                continue

            plan, exec_result = result
            signal = _run_phase3(plan, exec_result)
            if signal == "quit":
                return
            # signal == "menu" → 아래 루프 계속 (Phase 1 복귀)
            continue

        # ── 자연어: LLM에게 의도 해석 + 도구 안내 위임 ──
        try:
            response = orch.chat(user_in, on_progress=tui.show_event)
            tui.show_response(response)
        except Exception as e:
            tui.show_error(f"{type(e).__name__}: {e}")


# ════════════════════════════════════════════════════════════════
# Phase 2 — SCM 실행 (Planner → Validator → Executor → Synthesizer)
# ════════════════════════════════════════════════════════════════

def _run_phase2(
    query: str,
    use_llm: bool,
    verbose: bool,
) -> Optional[tuple[dict, dict]]:
    """Phase 2 파이프라인 1회 실행. 성공 시 (plan, exec_result), 실패 시 None.

    실패 시 None 반환해 호출자(Phase 1 루프)가 상황을 판단하도록 — 예외 전파 안 함.
    예외를 던지면 Phase 1 메뉴까지 내려가서 루프가 끊김.
    """

    console.print("\n[bold cyan]━━━ Phase 2 — SCM 실행 ━━━[/bold cyan]")
    planner = LLMPlanner() if use_llm else RuleBasedPlanner()

    console.print("[cyan]▶ Planner...[/cyan]")
    try:
        plan = planner.plan(query)
    except Exception as e:
        console.print(f"[red]✖ Planner 오류:[/red] {type(e).__name__}: {e}")
        return None

    if plan.get("clarification_needed"):
        console.print("[yellow]━━ Planner 가 되묻기를 요청했습니다 ━━[/yellow]")
        # question 은 멀티라인일 수 있음 — 그대로 출력 (개행 보존)
        console.print(plan.get("question") or "질의가 불명확합니다.")
        console.print(
            "[dim]→ Phase 1 탐색 루프로 돌아갑니다. "
            "자연어로 의도를 설명하거나, 단일 기간·단일 모델로 쪼갠 뒤 `/scm agent`로 재시도하세요.[/dim]"
        )
        return None

    console.print("[cyan]▶ Validator...[/cyan]")
    try:
        validate_plan(plan)
    except PlanValidationError as e:
        console.print(f"[red]✖ Plan 검증 실패:[/red] {e}")
        return None

    if verbose:
        console.print(
            f"[dim]Plan {plan['plan_id']}: "
            f"{' → '.join(s['function'] for s in plan['dag'])}[/dim]"
        )

    console.print("[cyan]▶ Executor...[/cyan]")
    try:
        exec_result = execute_plan(plan)
    except PlanExecutionError as e:
        console.print(f"[red]✖ 실행 오류:[/red] {e}")
        return None

    console.print(f"[dim]실행 로그: {exec_result['log_path']}[/dim]")
    console.print("[cyan]▶ 보고서 생성...[/cyan]\n")
    console.print(Markdown(synthesize(exec_result)))
    return plan, exec_result


# ════════════════════════════════════════════════════════════════
# Phase 3 — 해석 대화 (plan_log_read, read-only)
# ════════════════════════════════════════════════════════════════

def _run_phase3(plan: dict, exec_result: dict) -> str:
    """Phase 3 대화 루프. 반환값: "quit" | "menu".

    "menu" 반환 시 호출자(Phase 1 루프)가 탐색으로 복귀, "quit" 시 완전 종료.
    Orchestrator는 매 Phase 3 진입마다 새로 생성 — plan_id 별 컨텍스트 격리.
    """

    from agent_v2.src.orchestrator import Orchestrator
    from agent_v2.src.tools.registry import ToolRegistry
    from agent_v2.src.ui.tui import AgentTUI

    tui = AgentTUI(console=console)
    orch = Orchestrator(registry=ToolRegistry(mode="phase3"))

    # 방금 실행된 Plan 요약을 system context에 주입 — LLM이 정확한 plan_id 인용 가능하게
    ctx_result = orch.registry.dispatch(
        "plan_log_read",
        {"plan_id": plan["plan_id"], "section": "summary"},
    )
    if not ctx_result.is_error:
        orch.add_context(
            "[방금 실행된 Phase 2 Plan 요약]\n"
            f"```json\n{ctx_result.content}\n```\n"
            "사용자가 '방금 결과', '권고 근거', '수치 출처' 등을 묻거든 "
            "plan_log_read tool로 상세 정보를 가져와 정확한 수치로 답하라."
        )

    console.print()
    console.print("[bold magenta]━━━ Phase 3 — 해석 대화 ━━━[/bold magenta]")
    console.print(f"[dim]Plan({plan['plan_id']}) 컨텍스트 주입됨.[/dim]")
    console.print("[dim]다른 도구 탐색: [yellow]/menu[/yellow]   종료: [yellow]quit[/yellow][/dim]\n")

    turn = 0
    while True:
        turn += 1
        try:
            user_in = tui.ask(tui.user_prompt_label(turn))
        except (KeyboardInterrupt, EOFError):
            tui.show_info("대화 종료.")
            return "quit"

        if not user_in:
            turn -= 1
            continue

        low = user_in.lower()
        if low in {"quit", "exit", "bye", "종료", ":q"}:
            tui.show_info("대화 종료.")
            return "quit"
        if low in {"/menu", "/back"}:
            tui.show_info("Phase 1(탐색)으로 돌아갑니다.")
            return "menu"

        try:
            response = orch.chat(user_in, on_progress=tui.show_event)
            tui.show_response(response)
        except Exception as e:
            tui.show_error(f"{type(e).__name__}: {e}")


@app.command()
def sample_data():
    """실제 데이터의 간이 통계를 출력. 설치·경로 검증용."""

    # 지연 import — 이 커맨드를 쓰지 않는 사용자의 로딩 시간 단축
    import pandas as pd
    from src.paths import kosis_csv

    for code in ["C22", "C25"]:
        path = kosis_csv(code)
        df = pd.read_csv(path, encoding="utf-8-sig")
        ship = df["출하지수"].astype(float)

        # 5개 핵심 통계만 — 산술평균/표준편차/최근3M 평균/최소/최대
        console.print(f"[bold cyan]{code}[/bold cyan]: "
                      f"n={len(df)}, "
                      f"mean={ship.mean():.1f}, "
                      f"std={ship.std(ddof=1):.2f}, "
                      f"last3avg={ship.tail(3).mean():.1f}, "
                      f"range=[{ship.min():.1f}, {ship.max():.1f}]")


# 파이썬 표준 엔트리포인트
# `python -m src.cli.main` 또는 `python code_v2/src/cli/main.py`로 실행
if __name__ == "__main__":
    app()
