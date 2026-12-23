"""Interactive Supermarket Sales Analytics Dashboard (Streamlit).

Run locally with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import math
import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "supermarket_sales_cleaned.csv")
MODELS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "trained_weights.json")

st.set_page_config(page_title="Supermarket Sales Analysis Dashboard", page_icon="🛒", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0B1412; color: #F0FDF9; }
    .kpi-card {
        background: #12211E; border: 1px solid #223832; border-left: 4px solid #10B981;
        border-radius: 10px; padding: 14px 18px; margin-bottom: 10px;
    }
    .kpi-lbl { color: #94B3A9; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .6px; }
    .kpi-val { color: #FFFFFF; font-size: 28px; font-weight: 800; margin-top: 3px; }
    .kpi-sub { color: #648279; font-size: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def predict_basket(
    weights: dict, unit_price: float, cust_type: str, gender: str, city: str, payment: str, is_weekend: int, is_q4: int, hour: int, product_line: str
) -> tuple[float, float]:
    branch = weights["meta"]["branch_map"].get(city, "A")
    x = [
        float(unit_price),
        1.0 if cust_type == "Member" else 0.0,
        1.0 if gender == "Female" else 0.0,
        1.0 if branch == "B" else 0.0,
        1.0 if branch == "C" else 0.0,
        1.0 if payment == "Ewallet" else 0.0,
        1.0 if payment == "Cash" else 0.0,
        float(is_weekend),
        float(is_q4),
        float(hour),
    ]
    for pl in weights["meta"]["product_lines"][:-1]:
        x.append(1.0 if product_line == pl else 0.0)
    x_arr = np.array(x, dtype=float)
    xs = (x_arr - np.array(weights["scaler_mean"])) / np.array(weights["scaler_std"])
    pred_total = float(np.clip(xs @ np.array(weights["ridge_weights"]) + weights["ridge_intercept"], 10.0, 1200.0))
    logit = float(xs @ np.array(weights["logistic_weights"]) + weights["logistic_intercept"])
    hv_prob = 1.0 / (1.0 + math.exp(-max(-35, min(35, logit))))
    return pred_total, hv_prob


def main() -> None:
    df = load_data()
    models = load_json(MODELS_PATH)
    weights = load_json(WEIGHTS_PATH)

    st.markdown(
        "<h1 style='color:#10B981;margin-bottom:0;'>🛒 Supermarket Sales Analysis</h1>"
        "<p style='color:#94B3A9;margin-top:2px;'>Data Cleaning • Retail Analytics • Prediction Models • Live Basket Estimator</p>",
        unsafe_allow_html=True,
    )

    st.sidebar.header("🎛️ Filter Sales")
    cities = st.sidebar.multiselect("Branch City", sorted(df["City"].unique()), default=sorted(df["City"].unique()))
    custs = st.sidebar.multiselect("Customer Type", ["Member", "Normal"], default=["Member", "Normal"])
    pays = st.sidebar.multiselect("Payment Method", sorted(df["Payment"].unique()), default=sorted(df["Payment"].unique()))
    pls = st.sidebar.multiselect("Product Line", sorted(df["Product line"].unique()), default=sorted(df["Product line"].unique()))

    filt = df[df["City"].isin(cities) & df["Customer type"].isin(custs) & df["Payment"].isin(pays) & df["Product line"].isin(pls)]

    rev = float(filt["Total"].sum()) if len(filt) else 0.0
    profit = float(filt["gross income"].sum()) if len(filt) else 0.0
    avg_b = float(filt["Total"].mean()) if len(filt) else 0.0
    avg_r = float(filt["Rating"].mean()) if len(filt) else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    for col, lbl, val, sub, border in [
        (k1, "Transactions", f"{len(filt):,}", f"{len(df):,} total", "#10B981"),
        (k2, "Total Revenue", f"${rev:,.0f}", f"Gross Income: ${profit:,.0f}", "#10B981"),
        (k3, "Avg Basket", f"${avg_b:,.2f}", f"High-Value ≥$400: {filt['IsHighValue'].mean()*100 if len(filt) else 0:.1f}%", "#38BDF8"),
        (k4, "Units Sold", f"{int(filt['Quantity'].sum()):,}", "Across filtered invoices", "#F59E0B"),
        (k5, "Avg Rating", f"{avg_r:.2f} / 10", "Customer satisfaction", "#14B8A6"),
    ]:
        col.markdown(
            f"<div class='kpi-card' style='border-left-color:{border};'><div class='kpi-lbl'>{lbl}</div>"
            f"<div class='kpi-val'>{val}</div><div class='kpi-sub'>{sub}</div></div>",
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3 = st.tabs(["📊 Sales Explorer", "🤖 Prediction Models", "🔮 Live Predictor"])
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            m_df = filt.groupby(["Month", "MonthName"])["Total"].sum().reset_index().sort_values("Month")
            st.altair_chart(
                alt.Chart(m_df).mark_line(point=True, strokeWidth=3, color="#10B981").encode(
                    x=alt.X("MonthName:N", sort=list(m_df["MonthName"]), title="Month"),
                    y=alt.Y("Total:Q", title="Revenue ($)"),
                    tooltip=["MonthName", alt.Tooltip("Total:Q", format=",.2f")],
                ).properties(height=320, title="Monthly Revenue Trend"),
                width="stretch",
            )
        with c2:
            pl_df = filt.groupby("Product line")["Total"].sum().reset_index()
            st.altair_chart(
                alt.Chart(pl_df).mark_bar(color="#14B8A6", cornerRadiusEnd=4).encode(
                    y=alt.Y("Product line:N", sort="-x", title=""),
                    x=alt.X("Total:Q", title="Revenue ($)"),
                    tooltip=["Product line", alt.Tooltip("Total:Q", format=",.2f")],
                ).properties(height=320, title="Revenue by Product Line"),
                width="stretch",
            )
        st.dataframe(filt[["Invoice ID", "Date", "City", "Customer type", "Product line", "Unit price", "Quantity", "Total", "Payment", "Rating"]].head(40), width="stretch")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Regression (Predict Transaction Total)")
            st.dataframe(pd.DataFrame(models["regression"]), width="stretch")
        with c2:
            st.subheader("Classification (High-Value ≥ $400)")
            st.dataframe(pd.DataFrame([{k: v for k, v in m.items() if k != "confusion_matrix"} for m in models["classification"]]), width="stretch")
        st.subheader("K-Means Basket Segments (k = 4)")
        st.dataframe(pd.DataFrame(models["clusters"]), width="stretch")

    with tab3:
        st.subheader("Predict Expected Transaction Total & High-Value Probability")
        p1, p2, p3 = st.columns(3)
        with p1:
            p_price = st.slider("Unit Price ($)", 10.0, 105.0, 62.0)
            p_pl = st.selectbox("Product Line", weights["meta"]["product_lines"])
            p_city = st.selectbox("Branch City", weights["meta"]["cities"])
        with p2:
            p_cust = st.selectbox("Customer Type", ["Member", "Normal"])
            p_gen = st.selectbox("Gender", ["Female", "Male"])
            p_pay = st.selectbox("Payment", weights["meta"]["payments"])
        with p3:
            p_hour = st.slider("Store Hour", 10, 20, 14)
            p_wknd = 1 if st.checkbox("Weekend Purchase?", value=True) else 0
            p_q4 = 1 if st.checkbox("Q4 Holiday Season (Oct-Dec)?", value=False) else 0
        ptot, prob = predict_basket(weights, p_price, p_cust, p_gen, p_city, p_pay, p_wknd, p_q4, p_hour, p_pl)
        verdict = "HIGH-VALUE ORDER (≥ $400)" if prob >= 0.5 else "STANDARD BASKET (< $400)"
        col = "#10B981" if prob >= 0.5 else "#F59E0B"
        r1, r2, r3 = st.columns(3)
        r1.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>Predicted Bill Total</div><div class='kpi-val'>${ptot:,.2f}</div><div class='kpi-sub'>Ridge Regression</div></div>", unsafe_allow_html=True)
        r2.markdown(f"<div class='kpi-card' style='border-left-color:#38BDF8;'><div class='kpi-lbl'>High-Value Probability</div><div class='kpi-val'>{prob*100:.1f}%</div><div class='kpi-sub'>Logistic Classifier</div></div>", unsafe_allow_html=True)
        r3.markdown(f"<div class='kpi-card' style='border-left-color:{col};'><div class='kpi-lbl'>Verdict</div><div class='kpi-val' style='font-size:19px;color:{col};'>{verdict}</div><div class='kpi-sub'>Threshold: 50%</div></div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
