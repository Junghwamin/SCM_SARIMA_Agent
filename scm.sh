#!/usr/bin/env bash
# code_v2/scm.sh — SCM Agent 런처 (Linux / macOS / WSL)
#
# 사용법:
#   ./scm.sh                           Phase 1(탐색) 메뉴 진입
#   ./scm.sh "플라스틱 7월 생산량?"     Phase 2 즉시 실행 → Phase 3 대화
#   ./scm.sh --no-llm "질의"            Rule-based planner
#   ./scm.sh -v "질의"                  verbose (DAG 덤프)
#
# 내부 동작:
#   1) PYTHONIOENCODING=utf-8 (한글 깨짐 방지)
#   2) 이 스크립트가 놓인 code_v2/ 디렉터리로 이동 (상대 import 안정화)
#   3) python -m src.cli.main interactive 에 인자 전달
#
# 첫 실행 전: chmod +x scm.sh

set -euo pipefail

export PYTHONIOENCODING=utf-8
cd "$(dirname "$(readlink -f "$0")")"

# python3 를 우선 시도, 없으면 python 폴백 (macOS 최신은 python3 만 존재)
if command -v python3 >/dev/null 2>&1; then
    exec python3 -m src.cli.main interactive "$@"
else
    exec python -m src.cli.main interactive "$@"
fi
