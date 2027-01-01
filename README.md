# Demand Planning · Forecast & Inventory Optimisation

[![Forecast checks](https://github.com/Banamert/demand-planning/actions/workflows/ci.yml/badge.svg)](https://github.com/Banamert/demand-planning/actions/workflows/ci.yml)

[Deutsch](README.de.md) | [Live bilingual simulator](https://banamert.github.io/demand-planning/) | [CSV plan](demo/replenishment.csv) | [Model results](demo/report.json)

**Python · scikit-learn · Time-series backtesting · Inventory planning · GitHub Actions**

A reproducible, AI-assisted portfolio learning project: predict daily retail demand and convert the forecast into an actionable, pack-rounded replenishment plan. The 8,760 daily observations across 12 products are **synthetic unconstrained demand**, not real transactions or professional work experience.

## Results

The model is selected on three rolling 28-day validation windows and evaluated on a separate final 28-day test (4–31 December 2026).

| Model | Validation WAPE | Held-out WAPE | Held-out MAE |
|---|---:|---:|---:|
| Seasonal naive (repeat prior week) | 17.77% | 17.33% | 8.75 units/day |
| Ridge regression | 10.39% | 10.19% | 5.15 units/day |

On this simulation, the ML model reduced held-out WAPE by **41.2% relative to the baseline**. Bias was +0.51% (aggregate overforecast). These figures are not real-world savings, accuracy guarantees or market benchmarks. The simulation deliberately contains learnable calendar, trend and promotion effects.

## Workflow

```mermaid
flowchart LR
 A[Synthetic daily SKU demand] --> B[Rolling origin validation]
 B --> C[Select model by WAPE]
 C --> D[Separate 28-day holdout]
 D --> E[Refit all historical data]
 E --> F[28-day demand forecast]
 F --> G[Inventory policy and what-if dashboard]
```

- **Feature engineering:** linear time trend, annual sine/cosine, weekday indicators and known-in-advance promotion schedules. No future target values are used. One regularised linear regression per SKU.
- **Validation:** train exclusively before each forecast origin; three disjoint validation windows, then the untouched test window. WAPE = sum of absolute error / sum of actual demand; MAE = mean absolute unit error. Final model is refit on all observed history to forecast 1–28 January 2027.
- **Inventory decision:** weekly periodic review. Inventory position = on hand + on order − backorders. Lead-time reorder point = cumulative forecast over lead time + safety stock. Order-up-to target covers lead time + seven days, plus z × validation-residual standard deviation × square root of the protection period. Recommended units = positive target gap rounded up to a case-pack multiple.
- **Default scenario:** 7 of 12 products have a positive recommended order. The remaining five require no order under the simulated assumptions.
- **Live simulator:** select a SKU and adjust lead time, desired service level and stock inputs. Compare historical/forecast demand, see reorder point, safety stock, target and recommended order, then export scenario CSV.

## Reproduce

Python 3.12 recommended; no external data, credentials or paid services.

```bash
python -m venv .venv
# Activate the virtual environment for your platform.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python forecast.py
```

Open `demo/index.html` in a browser. The generated JSON contains forecasts, test metrics and default inventory policies; the CSV is suitable for Excel or Power BI import (no PBIX file is supplied). GitHub Actions checks all 14 tests and regenerates the demo.

## Limitations and interview discussion

This is a simple weekly periodic-review planning policy, not a fully optimised enterprise planning system. It assumes fixed lead times, known future promotions, no capacity or supplier constraints, unconstrained demand and independent, approximately normal residuals. Service level is a model input rather than a guarantee. A production solution would address stockout-censored sales, seasonality drift, holiday calendars, uncertain lead times, costs, multi-echelon inventory and calibrated prediction intervals. Backtest the business policy against simulated stockouts and carrying costs before making procurement recommendations.

To discuss in an interview, reproduce the test, explain why random splits would leak time information, and show how pack sizes and incoming stock affect the order recommendation.
