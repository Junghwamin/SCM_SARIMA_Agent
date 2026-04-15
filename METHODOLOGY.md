# 방법론 — SARIMA + 개입분석 기반 수요 예측

> 본 문서는 `code_v3_sarima` 프로젝트의 수요 예측 설계를 통계적 근거와 함께 기록한다.
> 목적: (1) 구현 결정의 정당성 방어, (2) 논문 §3.2 (수요 예측 파트) 편입 초안, (3) 후속 연구자의 재현 가이드.

---

## 1. 문제 정의

KOSIS 광공업동향조사의 월별 출하지수(2020=100)는 2016-01 부터 2026-02 까지 **122 개월**의 시계열이다. 이 데이터로 *t+1* 시점의 수요를 예측할 때 세 가지 구조적 난점이 동시에 존재한다.

**난점 1 — 연간 계절성의 강도**: 한국 제조업 출하는 설·추석 연휴, 여름 휴가, 연말 재고 조정의 영향으로 뚜렷한 12개월 주기를 보인다. 이 신호를 포착하려면 계절성을 1급 변수로 다루는 모델이 필요하다.

**난점 2 — 구조적 충격(structural break)의 존재**: 2020-03 ~ 2021-06 기간 동안 COVID-19 로 인한 수요 급락·회복 곡선이 관측된다. 이는 일반적 계절 패턴이나 추세로 설명되지 않는 **외생적 일회성 충격**이며, 학습 데이터에 그대로 포함시키면 미래 예측 시 유사 패턴이 재발할 것이라는 잘못된 신호를 모델에 주입한다.

**난점 3 — 학습-평가 구간의 트레이드오프**: 충분한 통계 표본 확보를 위해 긴 학습 창(예: 10년)을 쓰면 pre-COVID regime 의 영향이 커지고, 짧은 창(예: 3년)을 쓰면 계절성 사이클 수가 부족해 추정 분산이 커진다.

기존 `code_v2` 구현은 **난점 1을 `seasonal=False` 하드코딩으로 포기**하고, **난점 2를 `lookback_months=36` cutoff 로 간접 회피**하는 접근을 택했다. 결과적으로 연간 계절성은 Prophet 한 모델에만 의존하고, COVID 시기의 정보는 단순 절단으로 폐기된다. 본 프로젝트는 세 난점을 모두 **명시적 모델링** 으로 해결한다.

---

## 2. 데이터

| 항목 | 값 |
|---|---|
| 출처 | KOSIS 광공업동향조사 — 출하지수(`出荷指數`), 생산지수(`生產指數`) |
| 업종 | KSIC 중분류 **C22** (고무·플라스틱), **C25** (금속가공) |
| 기간 | 2016-01 ~ 2026-02 (122 개월) |
| 단위 | 2020 년 연평균 = 100 으로 정규화된 지수 |
| 공개 여부 | 전량 공개, API 재다운로드 가능 |

공급 측 제약은 KAMP 사출성형기 운영 로그 7,996 행에서 도출된 4개 상수(`planned_hours`, `cycle_time_sec`, `uptime_ratio`, `defect_rate`)로 축약되어 `data/processed/kamp_capacity_params.json` 에 저장된다. 본 문서의 수요 예측 방법론과 독립적이므로 더 이상 다루지 않는다.

---

## 3. 학습 윈도우 선택 — 120 개월의 근거

본 프로젝트는 모든 모델에서 `lookback_months` 기본값을 **120** 으로 통일한다. 근거는 다음과 같다.

### 3.1 Prophet 연간 계절성 요구 조건

Taylor & Letham (2018, *PeerJ Preprints*) 의 원 논문은 연간 계절성(yearly seasonality)의 Fourier 계열 근사를 위해 **최소 2 사이클** 을 요구하지만, 안정적 계수 추정을 위해 **10+ 사이클** 을 권장한다. 공식 문서의 표현:

> *"We recommend at least two full cycles for the series, but performance improves meaningfully with more historical data."*

36 개월 = 3 사이클은 하한선을 간신히 통과하는 수준이며, 이 구간에서 Prophet 의 `seasonality_prior_scale` 기본값(10.0) 은 계절 성분에 과도한 자유도를 허용해 overfitting 위험이 크다. **120 개월 = 10 사이클** 은 권장 하한을 충족하며, 본 데이터가 허용하는 최장 구간이다.

### 3.2 SARIMA (P,D,Q,s=12) 안정 추정

Hyndman & Athanasopoulos (2021, *Forecasting: Principles and Practice*, ch. 9) 는 SARIMA 의 seasonal order (P, D, Q) 추정을 위해 **최소 n = 10·s = 120** 관측치를 권고한다. 이는 seasonal differencing 후에도 각 seasonal lag 에 대해 최소 10개의 독립 관측치를 확보하기 위함이다. 36 개월은 이 기준의 1/3 에 불과하며, `pmdarima.auto_arima` 의 stepwise 검색이 수렴하지 않거나 over-simplified (P, D, Q) = (0, 0, 0) 을 반환하는 경우가 빈번히 관찰된다.

### 3.3 moving_avg 에의 영향

단순 이동평균 모델의 평균 계산은 `series.tail(3)` 으로 lookback 과 무관하다. 그러나 분산 추정 `σ = series.std(ddof=1)` 은 lookback 전체를 참조하므로, 긴 창일수록 σ 추정이 안정된다. 120 개월 표준편차는 본 데이터의 **장기 변동성 상한** 을 반영해 95% CI 를 보수적으로 제공한다 (과도 약속 방지).

### 3.4 대안 — 60 개월 절충안의 기각 이유

"COVID 직전 2017-2019 구간의 정상 regime 만 반영하면 충분하다" 는 주장은 60 개월 절충안으로 이어질 수 있으나, 본 프로젝트는 이를 기각한다. 이유는 §4 의 **개입분석이 pre-COVID regime 의 '길이'가 아닌 '존재' 를 요구하기 때문** 이다. 개입 더미가 COVID 기간을 제외 구간으로 처리하는 순간, 나머지 pre·post-COVID 관측치 수가 많을수록 추정 정확도가 올라간다. 60 개월은 post-COVID 데이터만 거의 전부 포함하고 pre-COVID 데이터는 거의 없어, 개입분석의 강점을 활용할 수 없다.

---

## 4. 모델 선택

본 프로젝트는 4개 모델을 병렬 지원한다. 각 모델의 역할은 상이하다.

| 모델 | 내부 함수 | 역할 |
|---|---|---|
| `moving_avg` | `_forecast_moving_average` | 베이스라인. 평균 = tail(3), σ = train.std |
| `arima` | `_forecast_arima` | 하위 호환. `seasonal=False`, 단기 추세만 |
| **`sarima`** | `_forecast_sarima` | **기본값**. `auto_arima(seasonal=True, m=12, X=exog)` |
| `prophet` | `_forecast_prophet` | 비교 모델. `add_regressor("covid")` 로 개입 수용 |

### 4.1 왜 기본을 `sarima` 로 바꾸는가

`code_v2` 의 기본 `arima` 는 `auto_arima(..., seasonal=False, stepwise=True)` 로 설정되어 있었다. 이 설정은 (p, d, q) 만 탐색하고 seasonal order (P, D, Q, s) 를 고정 0 으로 둔다. 즉 "ARIMA" 라는 이름에도 불구하고 **계절성을 전혀 학습하지 않는** 모델이다. 코드 주석은 "계절성은 Prophet 이 담당" 이라고 설명하지만, 이 분업은 `arima` 옵션 존재 의미를 스스로 축소시킨다.

`sarima` 는 `auto_arima(..., seasonal=True, m=12)` 로 전환한다. `m=12` 은 월별 데이터의 연 주기를 지정하며, 내부적으로 `D` (seasonal differencing order) 자동 결정 + (P, Q) AIC 기반 탐색이 활성화된다. 실행 시간은 비계절 대비 3~5배 증가하지만 본 데이터 120 개월 규모에서 단일 예측에 수 초 수준이므로 운영에 영향 없다.

### 4.2 `arima` 옵션의 존치 이유

`model="arima"` 선택 시 `seasonal=False` 경로를 유지하는 것은 두 가지 목적이다. 첫째, `code_v2` 시대의 예측 결과 재현 가능성 보존 (논문 baseline 용). 둘째, 계절성이 약한 데이터셋(가설적 확장 시) 이나 계산 자원이 극히 제한된 상황에서의 대안 제공. 단, 본 데이터에서 `arima` 는 연구자가 명시적으로 선택할 때만 쓰이며, Planner 의 few-shot 예시·기본값은 모두 `sarima` 로 설정된다.

---

## 5. 개입분석 (Intervention Analysis) — 핵심 방법론

### 5.1 이론적 배경

Box & Tiao (1975, *Journal of the American Statistical Association*, "Intervention Analysis with Applications to Economic and Environmental Problems") 는 시계열에 발생한 **알려진 외생 사건** 의 효과를 모델에 명시 주입하는 일반 프레임워크를 제시했다. 핵심 아이디어는 다음과 같다:

```
y_t = μ_t + β · I_t + η_t
```

- `y_t` : 관측 시계열
- `μ_t` : ARIMA/SARIMA 구조로 설명되는 추세·계절·자기상관 성분
- `I_t` : **개입 지시 함수(intervention indicator)** — 사건 발생 기간에 1, 나머지에 0
- `β` : 개입의 평균 효과 (모델이 추정)
- `η_t` : 백색잡음 잔차

이 모델은 "COVID 기간의 큰 변동은 ARIMA 구조로 설명되지 않는 외생 충격" 이라는 사전 지식을 `I_t` 로 표현한다. 모델은 β 를 데이터에서 추정하면서 나머지 계수는 **개입 효과를 제거한 뒤의 기저 동학(baseline dynamics)** 에 맞춰 학습된다. 결과적으로:

1. **학습 구간 전체(120 개월)를 활용** 하면서도 COVID 이상치가 ARIMA 구조 추정을 오염시키지 않는다.
2. **예측 시** `I_{t+1} = 0` 을 주입하면 "정상 regime 하의 예측치" 가 자연스럽게 산출된다. β 항이 예측에서 사라진다.
3. **불확실성 정량화** 는 β 추정 오차와 ARIMA 잔차 분산이 분리되어 전달되므로, 95% CI 가 COVID 변동폭에 왜곡되지 않는다.

### 5.2 "왜 제거가 아닌 표식인가"

COVID 기간을 단순 제거(training set 에서 drop)하는 접근은 세 가지 심각한 결함을 가진다:

**결함 1 — 시간 연속성 파괴**: SARIMA 는 `y_t = f(y_{t-1}, y_{t-2}, …, y_{t-s}, y_{t-s-1}, …)` 의 재귀 구조를 가정한다. 중간 관측치를 drop 하면 lag 관계가 불연속해져, `auto_arima` 의 BIC/AIC 계산이 정의되지 않거나 왜곡된다.

**결함 2 — 정보 폐기**: COVID 이후의 회복 속도(β 의 부호·크기) 는 한국 제조업의 탄력성을 보여주는 귀중한 신호다. 제거는 이 신호를 함께 버린다.

**결함 3 — 임의성**: "어디부터 어디까지 제거할지" 의 경계 결정이 주관적이고, 결정 근거가 논문에 문서화되기 어렵다. 개입 더미는 동일한 경계를 쓰지만, 모델이 β 를 통해 **그 기간이 얼마나 비정상적이었는지** 를 스스로 정량화한다.

### 5.3 COVID 개입 창 — 2020-03 ~ 2021-06 (16 개월)

본 프로젝트는 개입 지시 함수를 다음과 같이 정의한다:

```
I_t = 1   if 2020-03 ≤ t ≤ 2021-06
I_t = 0   otherwise
```

이 16 개월 창의 근거:

- **시작 2020-03**: WHO 팬데믹 공식 선언(2020-03-11). 이 시점 전까지 한국 제조업 출하지수는 평시 범위 내 변동이었고, 2020-03 부터 급락이 관측된다.
- **종료 2021-06**: IMF *Regional Economic Outlook: Asia-Pacific* (April 2022) 및 산업연구원 제조업 회복 곡선 분석이 2021년 2분기까지를 "회복 단계 (recovery phase)" 로 분류. 2021-07 이후는 공급망 이슈가 있었으나 **제조업 출하 측면에서는 평시 수준 복귀** 로 판단된다.

대안으로 고려된 창:

- **2020-02 ~ 2020-12 (11 개월)**: 초기 shock 만 포함. 회복 과정의 비정상성은 반영 못 함. 기각.
- **2020-03 ~ 2022-12 (34 개월)**: 공급망 위기(반도체·원자재) 포함. 그러나 해당 기간은 *shock* 이 아닌 *공급 제약* 이며, 수요 측 지표인 출하지수에는 제한적 영향. 기각.

본 프로젝트는 `DemandInput.intervention_start` 와 `intervention_end` 필드를 노출해 연구자가 다른 창을 실험적으로 지정할 수 있게 한다. 기본값은 위 16 개월이다.

### 5.4 SARIMAX 구현 — `pmdarima` 경로

`statsmodels.tsa.statespace.sarimax.SARIMAX` 는 exog 변수를 직접 받지만 `(p, d, q, P, D, Q)` 는 사용자 지정이다. 본 프로젝트는 `pmdarima.auto_arima` 의 래퍼를 통해 **AIC 기반 자동 탐색 + exog 동시 학습** 을 수행한다:

```python
model = pm.auto_arima(
    train_series.values,
    X=exog_train,                    # shape: (n, 1), covid dummy
    seasonal=True, m=12,
    stepwise=True,
    suppress_warnings=True,
    error_action="ignore",
)
forecast, ci = model.predict(
    n_periods=1,
    X=exog_forecast,                 # shape: (1, 1), predict 시 더미 값
    return_conf_int=True,
    alpha=1 - inp.confidence_level,
)
```

`exog_forecast` 는 predict 시점(`target_period`) 이 개입 창 안에 들어가면 1, 밖이면 0 이다. 본 연구의 일반적 예측 대상(2026년 이후)은 모두 창 밖이므로 `exog_forecast = [[0]]` 가 자동 주입되어 예측값이 정상 regime 을 반영한다.

### 5.5 Prophet 경로 — `add_regressor`

Prophet 은 `add_regressor()` API 로 외생변수 주입을 지원한다. 본 프로젝트의 `_forecast_prophet` 은 `handle_outliers="intervention"` 시 다음 경로를 사용한다:

```python
model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
model.add_regressor("covid")
df["covid"] = exog_train.flatten()           # 학습 데이터에 더미 컬럼 추가
model.fit(df)

future = model.make_future_dataframe(periods=1, freq="MS")
future["covid"] = np.concatenate([exog_train.flatten(), exog_forecast.flatten()])
forecast = model.predict(future)
```

SARIMAX 와 수학적으로 동일한 개입 의미론이지만, Prophet 내부에서는 trend + yearly + covid regressor 가 가법 분해된다.

---

## 6. 평가 설계 — Walk-forward 백테스트

### 6.1 구조

`scripts/backtest.py` 는 2025-01 ~ 2026-02 의 14 개월을 hold-out 구간으로 두고, 각 시점에 대해:

1. 해당 시점 직전까지의 `lookback_months` 개월을 학습 구간으로 설정
2. 모델 학습 + 1 개월 예측
3. 예측치와 실제 관측치 비교

지표는 다음 4가지를 산출한다:

| 지표 | 정의 | 해석 |
|---|---|---|
| MAPE | 평균 절대 퍼센트 오차 | 예측 정확도 |
| Coverage | 실제값이 95% CI 안에 들어온 비율 | 불확실성 추정 타당성 |
| DFR | Demand Fulfillment Rate — 권고치가 실제를 충족한 비율 | 권고 보수성 |
| OOR | Over-Recommendation Rate — 권고치가 실제를 크게 초과한 비율 | 재고 낭비 |

### 6.2 실험 분리 — `--experiment-tag`

`code_v2` 의 baseline 결과(`lookback=36`, `arima` 비계절) 를 불변 보존하기 위해, backtest 결과는 `logs/backtests/{tag}/` 하위로 분리 저장된다:

```bash
# 기존 baseline 재현 (논문 §5 참조용)
python scripts/backtest.py --lookback 36 --model arima \
                           --experiment-tag baseline_lookback36

# 신규 SARIMA + intervention
python scripts/backtest.py --lookback 120 --model sarima --intervention \
                           --experiment-tag sarima_lookback120_intervention
```

논문 작성 시 두 디렉토리의 JSON 결과를 diff 하여 "개선 전/후" 비교 표를 삽입한다.

### 6.3 기대되는 검증 결과 (가설)

아직 실측 전이므로 **가설** 로 기록한다:

- **H1** — SARIMA + intervention 이 비계절 ARIMA 대비 MAPE 를 15% 이상 개선.
- **H2** — Coverage 가 0.90 → 0.93 근접 (95% CI 의 명목 수준에 근접).
- **H3** — 2021 ~ 2022 hold-out 포인트에서 baseline 은 COVID shock 의 잔영으로 CI 폭이 비정상적으로 크게 산출되는 반면, intervention 모델은 명목 수준 유지.

실측 후 본 §은 확정 수치로 업데이트된다.

---

## 7. 재현성

| 항목 | 고정값 |
|---|---|
| Python | 3.11.x |
| pmdarima | ≥ 2.0.0 |
| statsmodels | ≥ 0.14.0 |
| prophet | ≥ 1.1.0 (선택적) |
| pandas / numpy / scipy | `requirements.txt` 참조 |
| 난수 시드 | `pmdarima.auto_arima` 내부 BIC 검색은 결정적(stepwise) — 명시 시드 불필요 |
| 데이터 버전 | KOSIS 다운로드 시점 2026-03-01 기준, `data/raw/kosis/` 에 동결 |

모든 실험은 `scripts/backtest.py --experiment-tag {tag}` 로 실행되며 결과 JSON 에 다음 메타데이터를 함께 기록한다:

```json
{
  "timestamp": "2026-04-15T12:34:56",
  "git_commit": "abc1234",
  "args": {"lookback": 120, "model": "sarima", "intervention": true},
  "results": [...]
}
```

동일 커밋 + 동일 데이터로 실행하면 bit-identical 결과가 재생산된다.

---

## 8. 참고문헌

1. Box, G. E. P., & Tiao, G. C. (1975). *Intervention Analysis with Applications to Economic and Environmental Problems*. Journal of the American Statistical Association, 70(349), 70–79.
2. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
3. Taylor, S. J., & Letham, B. (2018). *Forecasting at scale*. The American Statistician, 72(1), 37–45.
4. IMF. (2022, April). *Regional Economic Outlook: Asia and Pacific*.
5. 산업연구원 (KIET). (2022). *한국 제조업 COVID-19 충격과 회복 경로 분석*. 연구보고서.

---

## 9. 변경 이력

| 일자 | 버전 | 변경 |
|---|---|---|
| 2026-04-15 | 1.0 | 초안 작성. SARIMA + COVID intervention (2020-03~2021-06), lookback 120 기본화 |

---

*본 문서는 `code_v3_sarima` 프로젝트의 설계 결정을 통계적 근거와 함께 기록합니다. 논문 §3.2 편입 시 그대로 옮기거나 축약 가능하도록 구성되어 있습니다.*
