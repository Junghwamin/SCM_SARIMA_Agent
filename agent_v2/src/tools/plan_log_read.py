"""
agent_v2/src/tools/plan_log_read.py — Phase A의 Plan 로그 읽기 도구

[격리 원칙 (Q1=C 준수)]
    이 tool이 agent_v2와 code_v2를 잇는 **유일한 다리**다.
    - 읽기만 가능 — 새 Plan 실행 트리거 불가
    - 화이트리스트(config.LOGS_PLANS_DIR) 안의 파일만 접근
    - "current" 매직 키워드로 가장 최근 로그 자동 선택 (Phase A→B 전환 직후 활용)

[활용 예시]
    LLM이 "방금 권고치가 어떻게 나왔지?"를 답할 때:
      → plan_log_read(plan_id="current") 호출
      → 가장 최신 plan_xxx.json 을 읽어 step별 결과 확인
      → 사용자에게 "demand=92.7, capacity=8152..." 같은 근거 제시
"""

from __future__ import annotations

import json                                            # JSON 로그 파싱
from typing import Any, ClassVar                        # 클래스 레벨 속성

from agent_v2.src.tools.base import Tool, ToolResult
from agent_v2.src.config import LOGS_PLANS_DIR, is_path_allowed


class PlanLogReadTool(Tool):
    """Phase A 실행 로그(JSON)를 읽는 격리 안전 tool."""

    # ─────────── Anthropic Tool 메타 ───────────

    name: ClassVar[str] = "plan_log_read"

    description: ClassVar[str] = (
        "Phase A(SCM 연구 파이프라인)가 남긴 Plan 실행 로그(JSON)를 읽는다. "
        "사용자가 '방금 결과', '예측 수치', '권고 근거'를 물을 때, 또는 과거 특정 "
        "plan_id를 명시할 때 사용. 'current'를 plan_id로 주면 가장 최근 로그를 반환."
    )

    # JSON Schema — Claude는 이 스펙대로만 인자 전달
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "plan_id": {
                "type": "string",
                "description": (
                    "조회할 Plan ID. 'current'면 LOGS_PLANS_DIR에서 mtime 기준 "
                    "가장 최근 파일을 자동 선택."
                ),
            },
            "section": {
                "type": "string",
                "enum": ["all", "summary", "steps", "outputs"],
                "description": (
                    "응답 범위. all=전체 JSON, summary=plan_id+user_query+step수, "
                    "steps=step별 input/output, outputs=각 step output_sample 모음. "
                    "기본 'summary'."
                ),
            },
        },
        "required": ["plan_id"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        """Plan 로그 조회 실행."""

        plan_id = kwargs.get("plan_id", "")
        section = kwargs.get("section", "summary")

        # 'current' 매직 키워드 — 가장 최근 로그 자동 선택
        if plan_id == "current":
            log_path = self._find_latest_log()
            if log_path is None:
                return self.fail(
                    "logs/plans 디렉터리에 plan 로그가 없습니다. "
                    "Phase A를 먼저 실행해 plan을 생성하세요."
                )
        else:
            log_path = LOGS_PLANS_DIR / f"{plan_id}.json"

        # 화이트리스트 검증 — path traversal 차단 (예: "../../../etc/passwd")
        if not is_path_allowed(log_path):
            return self.fail(
                f"경로 접근 차단: {log_path}. 격리 정책상 logs/plans 외부는 읽을 수 없습니다."
            )

        if not log_path.exists():
            return self.fail(f"파일 없음: {log_path.name}")

        # 로그 파싱
        try:
            data = json.loads(log_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            return self.fail(f"JSON 파싱 실패: {e}")

        # section에 따른 응답 가공 — Claude가 토큰 절약 위해 필요한 부분만 받도록
        if section == "all":
            content = json.dumps(data, ensure_ascii=False, indent=2)
        elif section == "steps":
            steps = data.get("steps", [])
            content = json.dumps(steps, ensure_ascii=False, indent=2)
        elif section == "outputs":
            steps = data.get("steps", [])
            outputs = {s.get("output_var", f"step{i}"): s.get("output_sample")
                       for i, s in enumerate(steps)}
            content = json.dumps(outputs, ensure_ascii=False, indent=2)
        else:  # summary
            steps = data.get("steps", [])
            summary = {
                "plan_id": data.get("plan_id"),
                "user_query": data.get("user_query"),
                "planner": data.get("planner"),
                "started_at": data.get("started_at"),
                "finished_at": data.get("finished_at"),
                "n_steps": len(steps),
                "step_functions": [s.get("function") for s in steps],
            }
            content = json.dumps(summary, ensure_ascii=False, indent=2)

        return self.ok(
            content=content,
            file=str(log_path.name),
            section=section,
        )

    # ─────────── private ───────────

    def _find_latest_log(self):
        """LOGS_PLANS_DIR에서 mtime이 가장 최근인 .json 파일 경로 반환. 없으면 None."""

        if not LOGS_PLANS_DIR.exists():
            return None

        # glob으로 모든 plan_*.json 수집 — 다른 파일이 섞여도 안전
        candidates = list(LOGS_PLANS_DIR.glob("plan_*.json"))
        if not candidates:
            return None

        # 수정 시간 기준 가장 최근 — Phase A 직후라면 방금 생성된 파일
        return max(candidates, key=lambda p: p.stat().st_mtime)
