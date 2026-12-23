# Supermarket Sales Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning%20%26%20EDA-150458?logo=pandas)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-10B981?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end, GitHub-ready **Retail Data Science & Visualization project** analyzing supermarket transactions across 3 branches and 6 product lines with:

- **Data Cleaning & Accounting Reconciliation** — deduplication, Branch→City repair, missing-value imputation, outlier repair, whitespace/casing normalization, recalculated `cogs`/`Tax 5%`/`Total`/`gross income`, and 9 engineered features
- **Exploratory Data Analysis (EDA)** — branch revenue, product lines, monthly seasonality, hourly peak traffic, day-of-week patterns, payment mix, customer loyalty, and correlations
- **10 Publication-Quality Visualizations** — crisp emerald-themed PNG charts
- **Prediction Models** — leakage-free regression (Transaction `Total $`), High-Value Order classification (`≥ $400`), and K-Means (`k=4`) basket segmentation (pure NumPy + Pandas!)
- **Interactive Dashboards** — both a **Streamlit app** (`dashboard/app.py`) and a **standalone HTML dashboard** (`dashboard/supermarket_dashboard.html`) with live Basket Value & High-Value Order Predictor

---

## Dashboard Preview

![Supermarket Sales Interactive Dashboard](screenshots/02_dashboard_overview.png)

---

## Key Results Summary

### 1. Data Cleaning Audit
![Data Cleaning Before vs After](screenshots/03_cleaning_before_after.png)

### 2. Exploratory Analysis Highlights
- **Total Transactions:** **1,500** (**9,035 units sold**)
- **Total Revenue:** **$507,991.67** (**$24,190.08** gross income)
- **Average Basket / Rating:** **$338.66** / **7.15 out of 10**
- **Top Branch:** **Yangon** • **Top Product Line:** **Electronic accessories**
- **Peak Month / Store Hour:** **December** / **14:00**

### 3. Prediction Models (80/20 Split • 15 Pre-Quantity Features)

| Task | Model | Key Metrics |
|---|---|---|
| Regression (`Total $`) | Baseline (Mean) | RMSE `$221.83` • MAE `$185.81` • R² `-0.0011` |
| Regression (`Total $`) | **Ridge Regression** | **RMSE `$158.42` • MAE `$122.12` • R² `0.4894`** |
| Regression (`Total $`) | Boosted Stumps (GBDT) | RMSE `$159.20` • MAE `$122.93` • R² `0.4844` |
| Classification (`≥ $400`) | **Gaussian Naive Bayes** | **Acc `0.7700` • Prec `0.6476` • Rec `0.6800` • F1 `0.6634`** |
| Classification (`≥ $400`) | Logistic Regression | Acc `0.7567` • Prec `0.6517` • Rec `0.5800` • F1 `0.6138` |
| Classification (`≥ $400`) | KNN (`k=11`) | Acc `0.7300` • Prec `0.6338` • Rec `0.4500` • F1 `0.5263` |

---

## Charts & Output Screenshots

![Charts Gallery](screenshots/04_charts_gallery.png)

<details>
<summary><b>View Terminal Pipeline Output Screenshot</b></summary>

![Pipeline Terminal Output](screenshots/01_pipeline_terminal_output.png)
</details>

All 10 individual charts are saved in [`charts/`](charts/):
1. `01_revenue_by_branch.png`
2. `02_revenue_by_product_line.png`
3. `03_monthly_revenue_trend.png`
4. `04_payment_methods.png`
5. `05_hourly_sales_pattern.png`
6. `06_customer_type_and_gender.png`
7. `07_branch_product_heatmap.png`
8. `08_sales_by_day_of_week.png`
9. `09_prediction_model_performance.png`
10. `10_correlation_heatmap.png`

---

## Quickstart

```bash
pip install -r requirements.txt
python src/run_pipeline.py
streamlit run dashboard/app.py
```

Or open `dashboard/supermarket_dashboard.html` directly in any browser!

## License
Released under the [MIT License](LICENSE).
