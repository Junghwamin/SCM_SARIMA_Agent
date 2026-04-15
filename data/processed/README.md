# Processed 데이터 (함수 입력 계층)

본 폴더는 Layer 2 함수들이 **직접 읽는** 최종 데이터를 담는다. `raw/` 와 달리 본 폴더의 파일은 Pydantic 계약에 정확히 맞춰야 하며, 함수의 재현성을 담보하는 역할을 한다.

---

## 1. 파일 목록과 용도

| 파일명 | 형식 | 읽는 함수 | 설명 |
|--------|------|----------|------|
| `kosis_{업종코드}.parquet` | Parquet | `f_demand`, `f_production`, `f_inventory_trend`, `f_risk_score` | 업종별 월 시계열 |
| `kamp_capacity_params.json` | JSON | `f_capacity` | 공장 제약 4개 상수 |
| `industry_config.json` | JSON | 전체 함수 공용 | 업종 환산계수, 리드타임, 서비스수준 등 |

## 2. kosis_{업종코드}.parquet 스키마

### 컬럼 정의

| 컬럼명 | 타입 | 제약 | 의미 |
|--------|------|------|------|
| `year_month` | `date` (월 첫날) | not null, unique | 관측 연월 |
| `industry_code` | `str` (KSIC 중분류) | not null | 예: `"C22"` |
| `production_index` | `float32` | ≥ 0 | 생산지수 (2015=100) |
| `shipment_index` | `float32` | ≥ 0 | 출하지수 (2015=100) |
| `inventory_index` | `float32` | ≥ 0 | 재고지수 (2015=100) |
| `source_snapshot` | `str` (ISO8601) | not null | 수집 시점 (잠정치 추적용) |

### Pydantic 모델 (예정)

```python
from datetime import date
from pydantic import BaseModel, Field

class KosisMonthlyRow(BaseModel):
    year_month: date
    industry_code: str = Field(pattern=r"^C\d{2}$")
    production_index: float = Field(ge=0)
    shipment_index: float = Field(ge=0)
    inventory_index: float = Field(ge=0)
    source_snapshot: str
```

### 예시 행

```
year_month  | industry_code | production_index | shipment_index | inventory_index | source_snapshot
2025-01-01  | C22           | 102.3            | 105.1          | 98.7            | 2026-04-11T09:00:00+09:00
2025-02-01  | C22           | 104.1            | 108.3          | 100.2           | 2026-04-11T09:00:00+09:00
```

## 3. kamp_capacity_params.json 스키마

```json
{
  "dataset_name": "string",
  "extracted_at": "ISO8601 datetime",
  "source_period": "YYYY-MM-DD ~ YYYY-MM-DD",
  "parameters": {
    "cycle_time_sec": "float > 0",
    "uptime_ratio": "float in [0, 1]",
    "defect_rate": "float in [0, 1]",
    "planned_hours_per_month": "float > 0"
  },
  "notes": "string"
}
```

**읽는 함수**: `f_capacity`

**출력**: 월 양품 생산능력 (개수)

## 4. industry_config.json 스키마

업종별 운영 파라미터를 한 곳에 모은 설정 파일. 시나리오 분석 시 이 파일만 바꾸면 전체 파이프라인 재계산이 가능하다.

```json
{
  "C22": {
    "display_name": "고무 및 플라스틱제품 제조업",
    "base_year_volume": 1000,
    "lead_time_months": 2,
    "service_level": 0.95,
    "order_cost_krw": 50000,
    "holding_cost_krw_per_unit_year": 3000
  }
}
```

### 각 파라미터 의미

| 키 | 단위 | 용도 |
|----|------|------|
| `base_year_volume` | 개/월 | 지수 100이 실제 몇 개인지. 지수→개수 환산계수 |
| `lead_time_months` | 월 | `f_reorder_point`, `f_safety_stock` 의 L |
| `service_level` | 0~1 | `f_safety_stock` 의 Z 상수로 변환 (0.95 → 1.65) |
| `order_cost_krw` | 원 | `f_eoq` 의 S (주문 1회 고정비용) |
| `holding_cost_krw_per_unit_year` | 원 | `f_eoq` 의 H (1개 1년 보관비) |

## 5. 데이터 생성 파이프라인

```
raw/kosis/*.csv
    │
    ▼  (1) 결측치 처리, 이상치 플래그
interim/kosis_clean_*.csv
    │
    ▼  (2) Pydantic 검증 + Parquet 변환
processed/kosis_C22.parquet          ◄── f_demand, f_production, f_inventory_trend, f_risk_score
                                         여기를 읽음

raw/kamp/sensor_logs.*
    │
    ▼  (3) 사이클·가동·불량 추출 스크립트
processed/kamp_capacity_params.json  ◄── f_capacity 여기를 읽음

(수동 작성)
processed/industry_config.json       ◄── 모든 정책 함수가 읽음
```

## 6. 재현성 규칙

- `processed/` 의 모든 파일은 **스크립트로 재생성 가능해야 한다**. 수동 편집 금지.
- 재생성 스크립트는 `src/data_pipeline/` (추후 생성 예정) 에 두고, 각 파일에 생성 명령을 주석으로 기록한다.
- `processed/` 파일이 바뀌면 Layer 2 함수의 단위 테스트를 반드시 재실행한다.

## 7. 현재 상태

- [ ] Pydantic 모델 정의
- [ ] 데이터 생성 스크립트 작성
- [ ] 검증 테스트 스위트 작성
- [ ] 실제 파일 생성 (raw 수집 이후)

**본 문서는 실제 파일이 존재하기 전에 작성된 계약 명세다.** 실제 파일이 생성된 이후 본 문서의 예시 행이 실제 데이터와 일치하는지 재확인할 것.
