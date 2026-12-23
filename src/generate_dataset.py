"""Generate a realistic Supermarket Sales raw dataset (CSV).

Mirrors the popular public Kaggle Supermarket Sales schema
(`aungpyaeap/supermarket-sales`, 1,000+ transactions):
`Invoice ID, Branch, City, Customer type, Gender, Product line, Unit price,
Quantity, Tax 5%, Total, Date, Time, Payment, cogs, gross margin percentage,
gross income, Rating`

Intentional data quality issues (missing values, exact duplicate invoices,
extra whitespace, mixed casing, and a few negative/outlier quantities & ratings)
are injected so `src/data_cleaning.py` demonstrates realistic cleaning steps.
"""

from __future__ import annotations

import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "raw", "supermarket_sales_raw.csv")

BRANCHES = [
    ("A", "Yangon", 0.34),
    ("B", "Mandalay", 0.32),
    ("C", "Naypyitaw", 0.34),
]

PRODUCT_LINES = [
    ("Food and beverages", (12.0, 92.0), 0.18),
    ("Fashion accessories", (14.0, 98.0), 0.17),
    ("Electronic accessories", (18.0, 99.0), 0.17),
    ("Sports and travel", (16.0, 97.0), 0.16),
    ("Home and lifestyle", (15.0, 96.0), 0.16),
    ("Health and beauty", (11.0, 90.0), 0.16),
]

PAYMENTS = [("Ewallet", 0.35), ("Cash", 0.34), ("Credit card", 0.31)]


def weighted_choice(items, probs):
    p = np.array(probs, dtype=float)
    p /= p.sum()
    return int(np.random.choice(len(items), p=p))


def build_dataset(n_unique: int = 1500, n_duplicates: int = 30) -> pd.DataFrame:
    start_date = datetime(2025, 1, 1)
    used_ids: set[str] = set()
    rows = []

    for i in range(n_unique):
        # Unique Invoice ID like 750-67-8428
        while True:
            inv_id = f"{random.randint(100, 999)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}"
            if inv_id not in used_ids:
                used_ids.add(inv_id)
                break

        b_idx = weighted_choice(BRANCHES, [x[2] for x in BRANCHES])
        branch, city, _ = BRANCHES[b_idx]

        # Members slightly more frequent in Branch C & A
        mem_prob = {"A": 0.50, "B": 0.48, "C": 0.54}[branch]
        cust_type = "Member" if random.random() < mem_prob else "Normal"
        gender = "Female" if random.random() < 0.51 else "Male"

        # Gender affinities for product lines (mild realistic variation)
        pl_probs = [x[2] for x in PRODUCT_LINES]
        if gender == "Female":
            pl_probs = [0.20, 0.20, 0.14, 0.15, 0.17, 0.14]
        else:
            pl_probs = [0.16, 0.14, 0.20, 0.17, 0.15, 0.18]
        p_idx = weighted_choice(PRODUCT_LINES, pl_probs)
        product_line, (p_lo, p_hi), _ = PRODUCT_LINES[p_idx]

        unit_price = round(float(np.random.uniform(p_lo, p_hi)), 2)

        # Quantity (1-10), Members & weekend shoppers buy slightly larger baskets
        day_offset = random.randint(0, 364)
        tx_date = start_date + timedelta(days=day_offset)
        is_weekend = tx_date.weekday() >= 5

        base_q = np.random.choice(range(1, 11), p=[0.08, 0.08, 0.09, 0.10, 0.11, 0.11, 0.11, 0.10, 0.11, 0.11])
        if cust_type == "Member" and random.random() < 0.35:
            base_q = min(10, base_q + 1)
        if is_weekend and random.random() < 0.30:
            base_q = min(10, base_q + 1)
        quantity = int(base_q)

        # Subtle seasonal demand variation in Q4
        if tx_date.month in (11, 12) and random.random() < 0.28:
            unit_price = round(min(105.0, unit_price * np.random.uniform(1.03, 1.12)), 2)

        # Realistic store opening hours 10:00 - 20:59 with midday & evening peaks
        hour = int(np.random.choice(
            range(10, 21),
            p=[0.06, 0.07, 0.09, 0.11, 0.10, 0.08, 0.08, 0.10, 0.11, 0.12, 0.08],
        ))
        minute = random.randint(0, 59)
        tx_time = f"{hour:02d}:{minute:02d}"

        pay_idx = weighted_choice(PAYMENTS, [x[1] for x in PAYMENTS])
        payment = PAYMENTS[pay_idx][0]

        cogs = round(unit_price * quantity, 2)
        tax_5 = round(cogs * 0.05, 4)
        total = round(cogs + tax_5, 4)
        gross_margin_pct = 4.761904762
        gross_income = tax_5

        # Rating (4.0 - 10.0) driven by subtle learnable signals + noise
        base_rating = 6.85
        if cust_type == "Member":
            base_rating += 0.38
        if branch == "C":
            base_rating += 0.22
        elif branch == "B":
            base_rating -= 0.15
        base_rating += {
            "Food and beverages": 0.28,
            "Health and beauty": 0.15,
            "Fashion accessories": 0.12,
            "Sports and travel": 0.02,
            "Electronic accessories": -0.05,
            "Home and lifestyle": -0.18,
        }[product_line]
        if payment == "Ewallet":
            base_rating += 0.12
        if hour in (18, 19, 20):
            base_rating -= 0.18
        if quantity >= 8:
            base_rating -= 0.12
        rating = round(float(np.clip(base_rating + np.random.normal(0, 1.35), 4.0, 10.0)), 1)

        rows.append({
            "Invoice ID": inv_id,
            "Branch": branch,
            "City": city,
            "Customer type": cust_type,
            "Gender": gender,
            "Product line": product_line,
            "Unit price": unit_price,
            "Quantity": quantity,
            "Tax 5%": tax_5,
            "Total": total,
            "Date": tx_date.strftime("%m/%d/%Y"),
            "Time": tx_time,
            "Payment": payment,
            "cogs": cogs,
            "gross margin percentage": gross_margin_pct,
            "gross income": gross_income,
            "Rating": rating,
        })

    df = pd.DataFrame(rows)

    # Inject realistic dirty-data issues for Data Cleaning demonstration
    df.loc[df.sample(frac=0.04, random_state=1).index, "Rating"] = np.nan
    df.loc[df.sample(frac=0.025, random_state=2).index, "Payment"] = np.nan
    df.loc[df.sample(frac=0.02, random_state=3).index, "Customer type"] = np.nan
    df.loc[df.sample(frac=0.015, random_state=4).index, "Unit price"] = np.nan
    df.loc[df.sample(frac=0.012, random_state=5).index, "City"] = np.nan

    # Whitespace & inconsistent casing
    ws_pl = df.sample(n=30, random_state=6).index
    df.loc[ws_pl, "Product line"] = "  " + df.loc[ws_pl, "Product line"].astype(str) + "  "

    case_pay = df.sample(n=24, random_state=7).index
    mp = df.loc[case_pay, "Payment"].notna()
    df.loc[case_pay[mp], "Payment"] = df.loc[case_pay[mp], "Payment"].astype(str).str.lower()

    case_gen = df.sample(n=18, random_state=8).index
    df.loc[case_gen, "Gender"] = df.loc[case_gen, "Gender"].astype(str).str.upper()

    # Outliers & invalid numeric entries
    out_idx = df.sample(n=6, random_state=9).index
    df.loc[out_idx[0], "Quantity"] = -3
    df.loc[out_idx[1], "Quantity"] = 45
    df.loc[out_idx[2], "Unit price"] = -15.50
    df.loc[out_idx[3], "Unit price"] = 480.00
    df.loc[out_idx[4], "Rating"] = 14.5
    df.loc[out_idx[5], "Rating"] = 1.2

    # Append exact duplicate transactions
    dups = df.sample(n=n_duplicates, random_state=10).copy()
    df = pd.concat([df, dups], ignore_index=True)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df


def main() -> None:
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df = build_dataset(n_unique=1500, n_duplicates=30)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Generated raw dataset: {OUTPUT_PATH}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    print("Missing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())


if __name__ == "__main__":
    main()
