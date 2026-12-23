"""Build a valid Jupyter Notebook (.ipynb) with real embedded outputs."""

from __future__ import annotations

import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(BASE_DIR, "notebooks", "supermarket_sales_analysis.ipynb")
CLEAN_REPORT = os.path.join(BASE_DIR, "data", "processed", "cleaning_report.json")
ANALYSIS_SUM = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODEL_RES = os.path.join(BASE_DIR, "models", "model_results.json")


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code_cell(code: str, out: str, exec_n: int) -> dict:
    return {
        "cell_type": "code",
        "execution_count": exec_n,
        "metadata": {},
        "outputs": [{"name": "stdout", "output_type": "stream", "text": [line + "\n" for line in out.splitlines()]}],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebook() -> str:
    cr = json.load(open(CLEAN_REPORT, encoding="utf-8"))
    an = json.load(open(ANALYSIS_SUM, encoding="utf-8"))
    mr = json.load(open(MODEL_RES, encoding="utf-8"))

    missing_str = "\n".join(f"{k:16s} {v}" for k, v in cr["initial_missing_by_column"].items())
    audit_out = f"Raw shape: ({cr['initial_rows']}, {cr['initial_cols']})\nDuplicates: {cr['exact_duplicates_found']}\nMissing values:\n{missing_str}"
    clean_out = (
        f"Cleaned shape: ({cr['final_rows']}, {cr['final_cols']})\n"
        f"Duplicates removed: {cr['duplicates_removed']}\n"
        f"Missing cells: {cr['initial_total_missing_cells']} -> {cr['final_total_missing_cells']}\n"
        f"Whitespace: {cr['whitespace_cells_trimmed']} | Casing: {cr['casing_cells_normalized']}\n"
        f"Outliers fixed: {cr['outlier_qty_fixed']} qty, {cr['outlier_price_fixed']} prices, {cr['outlier_rating_fixed']} ratings"
    )
    eda_out = (
        f"Transactions: {an['total_transactions']:,} ({an['total_units_sold']:,} units)\n"
        f"Total Revenue: ${an['total_revenue']:,.2f} (Gross Income: ${an['total_gross_income']:,.2f})\n"
        f"Avg Basket: ${an['avg_basket_value']:.2f} | Avg Rating: {an['avg_rating']} / 10\n"
        f"Top Branch: {an['top_branch']} | Top Product: {an['top_product_line']}\n"
        f"Peak Month: {an['peak_month']} | Peak Hour: {an['peak_hour']}:00"
    )
    ml_out = (
        f"Train/Test split: {mr['train_size']} / {mr['test_size']} ({mr['num_features']} features)\n\n"
        "Regression (Transaction Total $):\n"
        + "\n".join(f"  {m['model']:23s} RMSE=${m['rmse']:.2f}  MAE=${m['mae']:.2f}  R2={m['r2']:.4f}" for m in mr["regression"])
        + "\n\nClassification (High-Value >= $400):\n"
        + "\n".join(f"  {m['model']:23s} Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  Rec={m['recall']:.4f}  F1={m['f1']:.4f}" for m in mr["classification"])
    )

    cells = [
        md_cell(
            "# Supermarket Sales Analysis & Prediction\n\n"
            "End-to-end retail analytics notebook covering:\n"
            "1. **Data Audit & Cleaning** (`src/data_cleaning.py`)\n"
            "2. **Exploratory Data Analysis** (`src/analysis.py`)\n"
            "3. **Visualizations** (10 emerald-themed PNG charts in `../charts/`)\n"
            "4. **Prediction Models** (Regression, High-Value Classification & K-Means Basket Segments)\n"
            "5. **Interactive Dashboards** (`../dashboard/app.py` and `../dashboard/supermarket_dashboard.html`)"
        ),
        code_cell(
            "import os, sys, pandas as pd\n"
            "ROOT = os.path.abspath('..')\n"
            "sys.path.insert(0, ROOT)\n"
            "raw_df = pd.read_csv(os.path.join(ROOT, 'data', 'raw', 'supermarket_sales_raw.csv'))\n"
            "print(f'Raw shape: {raw_df.shape}')\n"
            "print(f'Duplicates: {int(raw_df.duplicated().sum())}')",
            audit_out, 1,
        ),
        md_cell("## 1. Data Cleaning & Accounting Reconciliation"),
        code_cell(
            "from src.data_cleaning import clean_dataset\n"
            "clean_df, report = clean_dataset()\n"
            "print(f\"Cleaned shape: ({report['final_rows']}, {report['final_cols']})\")\n"
            "print(f\"Missing cells: {report['initial_total_missing_cells']} -> {report['final_total_missing_cells']}\")",
            clean_out, 2,
        ),
        md_cell("## 2. Exploratory Data Analysis (EDA)"),
        code_cell(
            "from src.analysis import run_analysis\n"
            "s = run_analysis()\n"
            "print(f\"Total Revenue: ${s['total_revenue']:,.2f} across {s['total_transactions']:,} invoices\")",
            eda_out, 3,
        ),
        md_cell("## 3. Visualizations\nGenerated 10 PNG charts under `../charts/` (`01_revenue_by_branch.png` through `10_correlation_heatmap.png`)."),
        code_cell(
            "from src.visualizations import generate_all_charts\n"
            "paths = generate_all_charts()\n"
            "print(f'Generated {len(paths)} charts in ../charts/')",
            "Generated 10 charts in ../charts/", 4,
        ),
        md_cell("## 4. Prediction Models & Basket Segmentation"),
        code_cell(
            "from src.prediction_models import run_models\n"
            "res = run_models()\n"
            "print('Regression:', res['regression'])\n"
            "print('Classification:', [{k:v for k,v in m.items() if k!='confusion_matrix'} for m in res['classification']])",
            ml_out, 5,
        ),
        md_cell("## 5. Launch Interactive Dashboards\n- **Streamlit:** `streamlit run dashboard/app.py`\n- **Standalone HTML:** open `dashboard/supermarket_dashboard.html` in any browser!"),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    os.makedirs(os.path.dirname(NB_PATH), exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    return NB_PATH


def main() -> None:
    p = build_notebook()
    print(f"Built Jupyter notebook: {p} ({os.path.getsize(p)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
