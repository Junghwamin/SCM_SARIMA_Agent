# code_v2/scm.ps1 — SCM Agent 런처 (PowerShell)
#
# 사용법:
#   .\scm.ps1                           Phase 1(탐색) 메뉴 진입
#   .\scm.ps1 "플라스틱 7월 생산량?"    Phase 2 즉시 실행 → Phase 3 대화
#   .\scm.ps1 --no-llm "질의"            Rule-based planner
#   .\scm.ps1 -v "질의"                  verbose (DAG 덤프)
#
# 내부 동작:
#   1) PYTHONIOENCODING=utf-8 (한글 깨짐 방지)
#   2) 이 스크립트가 놓인 code_v2/ 디렉터리로 이동 (상대 import 안정화)
#   3) python -m src.cli.main interactive 에 인자 전달

$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
python -m src.cli.main interactive @args
