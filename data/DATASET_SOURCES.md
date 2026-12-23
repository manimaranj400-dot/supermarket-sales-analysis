# Dataset Sources & Schema Guide

## 1. Included Dataset (Ready to Run Out of the Box)
This repository ships with a **synthetic sample dataset** modeled directly on the popular public **Kaggle Supermarket Sales (`supermarket_sales.csv`)** schema across 3 retail branches (`A: Yangon`, `B: Mandalay`, `C: Naypyitaw`), 6 product lines, and a full 12-month transaction year.

| File | Rows | Columns | Purpose |
|---|---:|---:|---|
| `data/raw/supermarket_sales_raw.csv` | 1,530 | 17 | Raw transactions with injected missing values, duplicates, whitespace/casing errors, and numeric outliers |
| `data/processed/supermarket_sales_cleaned.csv` | 1,500 | 26 | Cleaned, deduplicated, recalculated, and feature-engineered transactions ready for EDA & ML |

> **Why synthetic for GitHub?** It runs 100% offline, reproduces deterministically (`seed=42`), spans a full year (Jan–Dec) for richer seasonality analysis, and includes realistic data-cleaning test cases.

---

## 2. Recommended Public Sources (Drop-in Replacements)

Replace `data/raw/supermarket_sales_raw.csv` with any of these public datasets and re-run `python src/run_pipeline.py`:

1. **Kaggle — Supermarket Sales (`aungpyaeap/supermarket-sales`)**
   - URL: https://www.kaggle.com/datasets/aungpyaeap/supermarket-sales
   - File: `supermarket_sales.csv` (1,000 transactions, 17 columns)
2. **Kaggle — Sample Superstore Dataset**
   - URL: https://www.kaggle.com/datasets/vivek468/superstore-dataset-final
3. **Govt Open Data / Retail & Consumer Price Archives**
   - URL: https://catalog.data.gov
4. **Public CSV (GitHub / UCI Online Retail)**
   - URL: https://archive.ics.uci.edu/dataset/352/online+retail

---

## 3. Column Dictionary (`supermarket_sales_cleaned.csv`)

| Column | Type | Description |
|---|---|---|
| `Invoice ID` | string | Unique invoice identifier |
| `Branch` | string | Store branch (`A`, `B`, `C`) |
| `City` | string | Branch city (`Yangon`, `Mandalay`, `Naypyitaw`) |
| `Customer type` | string | `Member` or `Normal` |
| `Gender` | string | `Female` or `Male` |
| `Product line` | string | One of 6 retail categories |
| `Unit price` | float | Price per unit (USD) |
| `Quantity` | int | Units purchased (1–10) |
| `Tax 5%` | float | Sales tax (`cogs × 0.05`) |
| `Total` | float | Total bill including tax (`cogs + Tax 5%`) |
| `Date` | date | Transaction date (`YYYY-MM-DD`) |
| `Time` | string | Transaction time (`HH:MM`) |
| `Payment` | string | `Ewallet`, `Cash`, or `Credit card` |
| `cogs` | float | Cost of goods sold (`Unit price × Quantity`) |
| `gross margin percentage` | float | Fixed gross margin (`4.7619%`) |
| `gross income` | float | Gross profit per transaction (`= Tax 5%`) |
| `Rating` | float | Customer satisfaction rating (4.0–10.0) |
| `Year`, `Month`, `MonthName` | int/str | Extracted calendar fields |
| `DayOfWeek`, `IsWeekend` | str/int | Day name & weekend flag |
| `Hour`, `TimeOfDay` | int/str | Purchase hour & bucket (`Morning`, `Afternoon`, `Evening`) |
| `BasketTier` | string | `Small (<$150)`, `Medium ($150-$400)`, `Large ($400+)` |
| `IsHighValue` | int | Binary target (`1` if `Total >= $400`, else `0`) |
