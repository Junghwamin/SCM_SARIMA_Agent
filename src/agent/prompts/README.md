# src/agent/prompts/ — LLM 시스템 프롬프트 · Few-shot 예시

## 개요
Planner / Synthesizer LLM에 주입되는 **프롬프트 리소스 저장소**.
코드와 분리해 프롬프트만 변경해도 재빌드 없이 반영되도록 외부 파일로 관리한다.

## 파일

| 파일 | 용도 | 크기 기준 |
|------|------|----------|
| `planner_system.md` | Planner LLM의 시스템 프롬프트 본문 | ≈ 80행 — 함수 스펙·동의어·규약 포함 |
| `planner_few_shot.json` | Planner few-shot 7개 (user + assistant tool_use 쌍) | 커버리지 > 95% 시나리오 |
| `synthesizer_system.md` | Synthesizer LLM 프롬프트 + 수치 보존 예시 | ≈ 60행 |

## 수정 규칙

### planner_system.md
- 함수 스펙 변경(인자 추가 등) 시 반드시 이 파일 갱신 — 안 하면 LLM이 잘못된 args 생성
- 동의어 확장 시 `synonyms.py` 와 함께 갱신 (두 곳 일치 유지)
- `[런타임에 주입]` placeholder는 `planner.py._load_system_prompt()` 가 오늘 날짜로 치환

### planner_few_shot.json
- 예시 하나가 동의어·상대시간·신뢰수준 하나씩 커버하도록 분산
- 모호 질의 예시 1개 포함해 `clarification_needed` 반환 패턴 학습
- 예시 추가 시 `_comment`/`_note` 필드로 의도 기록 (JSON 주석 대체)

### synthesizer_system.md
- "수치 변경 금지" 원칙 강조 — CoVe(`_verify_numeric_fidelity`)가 위반 감지
- 섹션 구조 고정 (요약/수요/공급/권고/주의사항) — 보고서 간 비교 가능성 확보

## 프롬프트 캐싱 대상
이 폴더의 모든 파일은 `planner.py` / `f_report.py` 에서 `cache_control: ephemeral` 로 캐싱된다.
5분 TTL 내 반복 호출 시 입력 토큰 비용 **최대 90%** 절감.

## 누가 읽는가
- LLM 튜닝 담당자 — 인식 실패 케이스 발견 시 few-shot 예시 추가
- 논문 심사자 — 프롬프트 투명성 확인
