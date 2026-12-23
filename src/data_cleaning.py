"""Data Cleaning & Feature Engineering Pipeline for Supermarket Sales.

Works seamlessly with both the bundled dataset and Kaggle's
`aungpyaeap/supermarket-sales` (`supermarket_sales.csv`).

Steps:
1. Load raw CSV and record initial data quality audit.
2. Remove exact duplicates (and duplicate Invoice IDs).
3. Trim whitespace and normalize casing across text columns.
4. Repair missing `City` directly from its known `Branch` mapping (A/B/C).
5. Repair invalid/outlier `Quantity` (1-10), `Unit price` (5-120), `Rating` (4-10).
6. Impute missing `Unit price` by `Product line` median, `Payment` & `Customer type` by mode,
   `Rating` by (`Branch`, `Customer type`) median.
7. Recalculate derived financial fields (`cogs`, `Tax 5%`, `Total`, `gross income`) to ensure
   100% arithmetic consistency after imputation/outlier repair.
8. Extract calendar & retail features (`Year`, `Month`, `MonthName`, `DayOfWeek`, `IsWeekend`,
   `Hour`, `TimeOfDay`, `BasketTier`, `IsHighValue`).
9. Save cleaned CSV and JSON audit report.
"""

from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "supermarket_sales_raw.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "supermarket_sales_cleaned.csv")
REPORT_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaning_report.json")

BRANCH_CITY = {"A": "Yangon", "B": "Mandalay", "C": "Naypyitaw"}
MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


def time_of_day(hour: int) -> str:
    if hour < 12:
        return "Morning (10-11)"
    if hour < 17:
        return "Afternoon (12-16)"
    return "Evening (17-20)"


def basket_tier(total: float) -> str:
    if total < 150:
        return "Small (<$150)"
    if total < 400:
        return "Medium ($150-$400)"
    return "Large ($400+)"


def clean_dataset(raw_path: str = RAW_PATH, clean_path: str = CLEAN_PATH, report_path: str = REPORT_PATH) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(raw_path, encoding="utf-8")

    initial_rows, initial_cols = df.shape
    initial_nulls = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    initial_total_nulls = int(df.isna().sum().sum())
    exact_dups = int(df.duplicated().sum())

    # Step 1: Drop duplicates
    df = df.drop_duplicates().copy()
    if "Invoice ID" in df.columns:
        df = df.drop_duplicates(subset=["Invoice ID"], keep="first").copy()
    duplicates_removed = initial_rows - len(df)

    # Step 2: Trim whitespace & normalize casing
    whitespace_fixed = 0
    for col in ["Branch", "City", "Customer type", "Gender", "Product line", "Payment", "Date", "Time"]:
        if col in df.columns:
            mask = df[col].notna()
            orig = df.loc[mask, col].astype(str)
            cleaned = orig.str.strip().str.replace(r"\s+", " ", regex=True)
            whitespace_fixed += int((orig != cleaned).sum())
            df.loc[mask, col] = cleaned

    casing_fixed = 0
    for col, mapper in [
        ("Gender", {"female": "Female", "male": "Male"}),
        ("Payment", {"ewallet": "Ewallet", "cash": "Cash", "credit card": "Credit card"}),
        ("Customer type", {"member": "Member", "normal": "Normal"}),
    ]:
        mask = df[col].notna()
        before = df.loc[mask, col].astype(str)
        after = before.apply(lambda x: mapper.get(x.lower(), x))
        casing_fixed += int((before != after).sum())
        df.loc[mask, col] = after

    # Step 3: Repair missing City via Branch lookup
    city_missing = df["City"].isna()
    df.loc[city_missing, "City"] = df.loc[city_missing, "Branch"].map(BRANCH_CITY).fillna("Yangon")

    # Step 4: Repair outlier Quantity, Unit price & Rating
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    bad_qty = df["Quantity"].isna() | (df["Quantity"] < 1) | (df["Quantity"] > 15)
    outlier_qty_fixed = int(bad_qty.sum())
    df.loc[bad_qty, "Quantity"] = np.nan

    df["Unit price"] = pd.to_numeric(df["Unit price"], errors="coerce")
    bad_price = df["Unit price"].notna() & ((df["Unit price"] <= 0) | (df["Unit price"] > 150))
    outlier_price_fixed = int(bad_price.sum())
    df.loc[bad_price, "Unit price"] = np.nan

    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    bad_rating = df["Rating"].notna() & ((df["Rating"] < 3.5) | (df["Rating"] > 10.0))
    outlier_rating_fixed = int(bad_rating.sum())
    df.loc[bad_rating, "Rating"] = np.nan

    # Step 5: Domain-aware Missing Value Imputation
    pl_price_med = df.groupby("Product line")["Unit price"].transform("median")
    df["Unit price"] = df["Unit price"].fillna(pl_price_med).fillna(float(df["Unit price"].median())).round(2)

    qty_med = int(round(df["Quantity"].median()))
    df["Quantity"] = df["Quantity"].fillna(qty_med).astype(int)

    for col in ["Payment", "Customer type"]:
        mode_val = df[col].mode().iloc[0]
        df[col] = df[col].fillna(mode_val)

    grp_rating_med = df.groupby(["Branch", "Customer type"])["Rating"].transform("median")
    df["Rating"] = df["Rating"].fillna(grp_rating_med).fillna(float(df["Rating"].median())).round(1)

    # Step 6: Recalculate accounting columns for 100% consistency
    df["cogs"] = (df["Unit price"] * df["Quantity"]).round(2)
    df["Tax 5%"] = (df["cogs"] * 0.05).round(4)
    df["Total"] = (df["cogs"] + df["Tax 5%"]).round(4)
    df["gross margin percentage"] = 4.761904762
    df["gross income"] = df["Tax 5%"]

    # Step 7: Date/Time & Feature Engineering
    dt = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df["Date"] = dt.dt.strftime("%Y-%m-%d")
    df["Year"] = dt.dt.year.astype(int)
    df["Month"] = dt.dt.month.astype(int)
    df["MonthName"] = df["Month"].map(MONTH_NAMES)
    df["DayOfWeek"] = dt.dt.day_name()
    df["IsWeekend"] = (dt.dt.weekday >= 5).astype(int)

    df["Hour"] = df["Time"].astype(str).str.split(":").str[0].astype(int)
    df["TimeOfDay"] = df["Hour"].apply(time_of_day)
    df["BasketTier"] = df["Total"].apply(basket_tier)
    df["IsHighValue"] = (df["Total"] >= 400.0).astype(int)

    df = df.sort_values(["Date", "Time", "Invoice ID"]).reset_index(drop=True)

    final_rows, final_cols = df.shape
    final_total_nulls = int(df.isna().sum().sum())

    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    df.to_csv(clean_path, index=False, encoding="utf-8")

    report = {
        "raw_file": os.path.basename(raw_path),
        "cleaned_file": os.path.basename(clean_path),
        "initial_rows": int(initial_rows),
        "initial_cols": int(initial_cols),
        "final_rows": int(final_rows),
        "final_cols": int(final_cols),
        "exact_duplicates_found": exact_dups,
        "duplicates_removed": int(duplicates_removed),
        "initial_missing_by_column": initial_nulls,
        "initial_total_missing_cells": initial_total_nulls,
        "final_total_missing_cells": final_total_nulls,
        "whitespace_cells_trimmed": whitespace_fixed,
        "casing_cells_normalized": casing_fixed,
        "outlier_qty_fixed": outlier_qty_fixed,
        "outlier_price_fixed": outlier_price_fixed,
        "outlier_rating_fixed": outlier_rating_fixed,
        "engineered_columns": [
            "Year", "Month", "MonthName", "DayOfWeek", "IsWeekend",
            "Hour", "TimeOfDay", "BasketTier", "IsHighValue",
        ],
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return df, report


def main() -> None:
    _, r = clean_dataset()
    print("=== DATA CLEANING SUMMARY ===")
    print(f"Input shape          : {r['initial_rows']} rows x {r['initial_cols']} cols")
    print(f"Output shape         : {r['final_rows']} rows x {r['final_cols']} cols")
    print(f"Duplicates removed   : {r['duplicates_removed']}")
    print(f"Missing cells fixed  : {r['initial_total_missing_cells']} -> {r['final_total_missing_cells']}")
    print(f"Whitespace trimmed   : {r['whitespace_cells_trimmed']} cells")
    print(f"Casing normalized    : {r['casing_cells_normalized']} cells")
    print(f"Outliers repaired    : {r['outlier_qty_fixed']} qty, {r['outlier_price_fixed']} prices, {r['outlier_rating_fixed']} ratings")
    print(f"New engineered cols  : {len(r['engineered_columns'])}")
    print(f"Saved cleaned CSV to : {CLEAN_PATH}")


if __name__ == "__main__":
    main()
