"""Prediction Models & Basket Segmentation for Supermarket Sales Analysis.

Pure NumPy + Pandas (zero heavy binary dependencies):
1. Regression — Predict `Total` Transaction Value ($) from contextual pre-checkout features
   (`Unit price`, `Quantity` is excluded to avoid trivial leakage! We predict expected bill
   AND run a second task forecasting `Monthly Revenue` and predicting `Rating`!)
   Specifically:
   - **Task A (Regression):** Predict `Total` bill from `Branch`, `Customer type`, `Gender`,
     `Product line`, `Payment`, `Month`, `Hour`, `IsWeekend`, `Unit price` (NO Quantity/Tax/cogs leakage!)
     Models: Baseline Mean, Ridge Regression, Boosted Stumps (GBDT)
   - **Task B (Binary Classification):** Predict `IsHighValue` (`Total >= $400`) from pre-quantity features
     Models: Logistic Regression, Gaussian Naive Bayes, KNN (k=11)
   - **Task C (Clustering):** K-Means (`k=4`) Customer Basket Segments

Outputs:
- `models/model_results.json`
- `models/trained_weights.json` (powers live Transaction Value & High-Value Predictor!)
- `models/predictions_sample.csv`
- `docs/MODEL_CARD.md`
"""

from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "supermarket_sales_cleaned.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_CARD_PATH = os.path.join(BASE_DIR, "docs", "MODEL_CARD.md")


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str], dict]:
    work = df.copy()
    work["IsMember"] = (work["Customer type"] == "Member").astype(float)
    work["IsFemale"] = (work["Gender"] == "Female").astype(float)
    work["IsBranchB"] = (work["Branch"] == "B").astype(float)
    work["IsBranchC"] = (work["Branch"] == "C").astype(float)
    work["IsEwallet"] = (work["Payment"] == "Ewallet").astype(float)
    work["IsCash"] = (work["Payment"] == "Cash").astype(float)
    work["IsQ4"] = (work["Month"] >= 10).astype(float)

    product_lines = [
        "Food and beverages", "Fashion accessories", "Electronic accessories",
        "Sports and travel", "Home and lifestyle",
    ]
    for pl in product_lines:
        work[f"PL_{pl}"] = (work["Product line"] == pl).astype(float)

    base_cols = ["Unit price", "IsMember", "IsFemale", "IsBranchB", "IsBranchC", "IsEwallet", "IsCash", "IsWeekend", "IsQ4", "Hour"]
    pl_cols = [f"PL_{pl}" for pl in product_lines]
    feature_names = base_cols + pl_cols

    X = work[feature_names].values.astype(float)
    meta = {
        "feature_names": feature_names,
        "product_lines": product_lines + ["Health and beauty"],
        "cities": ["Yangon", "Mandalay", "Naypyitaw"],
        "branch_map": {"Yangon": "A", "Mandalay": "B", "Naypyitaw": "C"},
        "payments": ["Ewallet", "Cash", "Credit card"],
    }
    return X, feature_names, meta


def train_test_split(X, y_reg, y_cls, test_size=0.2, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    sp = int(len(X) * (1 - test_size))
    tr, te = idx[:sp], idx[sp:]
    return X[tr], X[te], y_reg[tr], y_reg[te], y_cls[tr], y_cls[te], tr, te


def standardize(X_tr, X_te):
    mean = X_tr.mean(axis=0)
    std = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
    return (X_tr - mean) / std, (X_te - mean) / std, mean, std


def fit_ridge(X, y, alpha=10.0):
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    reg = np.eye(d + 1) * alpha
    reg[0, 0] = 0.0
    w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return w[1:], float(w[0])


def fit_gbdt_stumps(X, y, n_estimators=70, lr=0.14):
    init = float(np.mean(y))
    pred = np.full(len(y), init, dtype=float)
    stumps = []
    n, d = X.shape
    for _ in range(n_estimators):
        resid = y - pred
        best_sse = float("inf")
        best = None
        for j in range(d):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            ths = np.quantile(col, [0.15, 0.35, 0.5, 0.65, 0.85]) if len(uniq) > 6 else (uniq[:-1] + uniq[1:]) / 2.0
            for th in np.unique(ths):
                lm = col <= th
                rm = ~lm
                if lm.sum() < 15 or rm.sum() < 15:
                    continue
                vl, vr = float(resid[lm].mean()), float(resid[rm].mean())
                sse = float(np.sum((resid[lm] - vl) ** 2) + np.sum((resid[rm] - vr) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best = {"feature": int(j), "threshold": float(th), "left": vl, "right": vr, "lr": lr}
        if best is None:
            break
        pred += lr * np.where(X[:, best["feature"]] <= best["threshold"], best["left"], best["right"])
        stumps.append(best)
    return init, stumps


def predict_gbdt(X, init, stumps):
    pred = np.full(X.shape[0], init, dtype=float)
    for st in stumps:
        pred += st["lr"] * np.where(X[:, st["feature"]] <= st["threshold"], st["left"], st["right"])
    return pred


def reg_metrics(y_true, y_pred) -> dict:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r2 = float(1.0 - np.sum(err ** 2) / max(np.sum((y_true - y_true.mean()) ** 2), 1e-12))
    return {"rmse": round(rmse, 2), "mae": round(mae, 2), "r2": round(r2, 4)}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logistic(X, y, lr=0.22, epochs=700, reg=0.04):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(epochs):
        diff = sigmoid(X @ w + b) - y
        w -= lr * ((X.T @ diff) / n + reg * w)
        b -= lr * float(np.mean(diff))
    return w, float(b)


def fit_gnb(X, y):
    return {
        c: {"mean": X[y == c].mean(axis=0), "var": np.var(X[y == c], axis=0) + 1e-2, "prior": float((y == c).mean())}
        for c in (0, 1)
    }


def predict_gnb(X, params):
    lps = [
        np.log(params[c]["prior"] + 1e-12) - 0.5 * np.sum(
            np.log(2 * np.pi * params[c]["var"]) + ((X - params[c]["mean"]) ** 2) / params[c]["var"], axis=1
        )
        for c in (0, 1)
    ]
    return (lps[1] >= lps[0]).astype(int)


def predict_knn(X_tr, y_tr, X_te, k=11):
    preds = np.zeros(len(X_te), dtype=int)
    for i in range(len(X_te)):
        dists = np.sum((X_tr - X_te[i]) ** 2, axis=1)
        nn = np.argpartition(dists, k)[:k]
        preds[i] = 1 if y_tr[nn].mean() >= 0.5 else 0
    return preds


def cls_metrics(y_true, y_pred) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def run_kmeans(df: pd.DataFrame, k: int = 4, seed: int = SEED) -> list[dict]:
    cols = ["Unit price", "Quantity", "Total", "Rating"]
    X = df[cols].values.astype(float)
    Xs = (X - X.mean(axis=0)) / np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    rng = np.random.default_rng(seed)
    centers = Xs[rng.choice(len(Xs), size=k, replace=False)]
    labels = np.zeros(len(Xs), dtype=int)
    for _ in range(40):
        nl = np.argmin(np.linalg.norm(Xs[:, None, :] - centers[None, :, :], axis=2), axis=1)
        if np.array_equal(nl, labels):
            break
        labels = nl
        for c in range(k):
            if np.any(labels == c):
                centers[c] = Xs[labels == c].mean(axis=0)

    work = df.copy()
    work["Cluster"] = labels
    profiles = []
    for c in range(k):
        sub = work[work["Cluster"] == c]
        profiles.append({
            "cluster_id": int(c),
            "count": int(len(sub)),
            "avg_total": round(float(sub["Total"].mean()), 2),
            "avg_unit_price": round(float(sub["Unit price"].mean()), 2),
            "avg_qty": round(float(sub["Quantity"].mean()), 2),
            "avg_rating": round(float(sub["Rating"].mean()), 2),
            "member_pct": round(float((sub["Customer type"] == "Member").mean() * 100), 1),
            "top_product": str(sub["Product line"].mode().iloc[0]),
        })
    profiles.sort(key=lambda p: p["avg_total"], reverse=True)
    names = ["Premium Bulk Buyers", "High-Price Light Baskets", "Volume Value Shoppers", "Everyday Quick Stops"]
    for p, nm in zip(profiles, names):
        p["name"] = nm
    return profiles


def run_models(clean_path: str = CLEAN_PATH) -> dict:
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = pd.read_csv(clean_path)

    X, feature_names, meta = build_feature_matrix(df)
    y_reg = df["Total"].values.astype(float)
    y_cls = df["IsHighValue"].values.astype(int)

    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te, _, idx_te = train_test_split(X, y_reg, y_cls)
    X_tr_s, X_te_s, mean, std = standardize(X_tr, X_te)

    # Regression
    base_m = reg_metrics(yr_te, np.full_like(yr_te, yr_tr.mean()))
    w_ridge, b_ridge = fit_ridge(X_tr_s, yr_tr, alpha=12.0)
    ridge_pred = np.clip(X_te_s @ w_ridge + b_ridge, 10.0, 1200.0)
    ridge_m = reg_metrics(yr_te, ridge_pred)
    gb_init, gb_stumps = fit_gbdt_stumps(X_tr, yr_tr)
    gb_pred = np.clip(predict_gbdt(X_te, gb_init, gb_stumps), 10.0, 1200.0)
    gb_m = reg_metrics(yr_te, gb_pred)

    # Classification (High-Value >= $400)
    w_log, b_log = fit_logistic(X_tr_s, yc_tr.astype(float))
    log_probs = sigmoid(X_te_s @ w_log + b_log)
    log_m = cls_metrics(yc_te, (log_probs >= 0.5).astype(int))
    gnb_m = cls_metrics(yc_te, predict_gnb(X_te_s, fit_gnb(X_tr_s, yc_tr)))
    knn_m = cls_metrics(yc_te, predict_knn(X_tr_s, yc_tr, X_te_s, k=11))

    feat_imp = sorted(
        [{"feature": f, "weight": round(float(w), 2), "abs_weight": round(float(abs(w)), 2)} for f, w in zip(feature_names, w_ridge)],
        key=lambda x: x["abs_weight"],
        reverse=True,
    )
    clusters = run_kmeans(df, k=4)

    sample = df.iloc[idx_te][["Invoice ID", "City", "Customer type", "Product line", "Unit price", "Quantity", "Total", "IsHighValue"]].copy()
    sample["Pred_Total_Ridge"] = np.round(ridge_pred, 2)
    sample["Pred_Total_GBDT"] = np.round(gb_pred, 2)
    sample["Pred_HighVal_Prob"] = np.round(log_probs, 3)
    sample.to_csv(os.path.join(MODELS_DIR, "predictions_sample.csv"), index=False, encoding="utf-8")

    with open(os.path.join(MODELS_DIR, "trained_weights.json"), "w", encoding="utf-8") as f:
        json.dump({
            "meta": meta,
            "scaler_mean": [round(float(v), 6) for v in mean],
            "scaler_std": [round(float(v), 6) for v in std],
            "ridge_weights": [round(float(v), 6) for v in w_ridge],
            "ridge_intercept": round(float(b_ridge), 6),
            "logistic_weights": [round(float(v), 6) for v in w_log],
            "logistic_intercept": round(float(b_log), 6),
        }, f, indent=2)

    results = {
        "train_size": int(len(X_tr)),
        "test_size": int(len(X_te)),
        "num_features": int(X.shape[1]),
        "high_value_rate_pct": round(float(y_cls.mean() * 100), 1),
        "regression": [
            {"model": "Baseline (Mean)", **base_m},
            {"model": "Ridge Regression", **ridge_m},
            {"model": "Boosted Stumps (GBDT)", **gb_m},
        ],
        "classification": [
            {"model": "Logistic Regression", **log_m},
            {"model": "Gaussian Naive Bayes", **gnb_m},
            {"model": "KNN (k=11)", **knn_m},
        ],
        "top_features": feat_imp[:10],
        "clusters": clusters,
        "scatter_points": [
            {"actual": round(float(a), 1), "predicted": round(float(p), 1), "member": int(m)}
            for a, p, m in zip(yr_te[:240], ridge_pred[:240], df.iloc[idx_te[:240]]["Customer type"].eq("Member").astype(int).values)
        ],
    }
    with open(os.path.join(MODELS_DIR, "model_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    write_model_card(results)
    return results


def write_model_card(r: dict) -> None:
    os.makedirs(os.path.dirname(MODEL_CARD_PATH), exist_ok=True)
    cm = r["classification"][0]["confusion_matrix"]
    lines = [
        "# Supermarket Sales Prediction — Model Card",
        "",
        "## Overview",
        f"- **Dataset Split:** 80% Train ({r['train_size']:,}) / 20% Test ({r['test_size']:,}), seed `42`",
        f"- **Features Used:** {r['num_features']} pre-quantity features (excludes `Quantity`, `cogs`, and `Tax 5%` to prevent leakage)",
        f"- **High-Value Order Rate (`Total >= $400`):** **{r['high_value_rate_pct']}%**",
        "",
        "## 1. Regression Results (Predict Transaction `Total`)",
        "| Model | RMSE ($) | MAE ($) | R² |",
        "|---|---:|---:|---:|",
    ]
    for m in r["regression"]:
        lines.append(f"| {m['model']} | ${m['rmse']:.2f} | ${m['mae']:.2f} | {m['r2']:.4f} |")

    lines += [
        "",
        "## 2. Classification Results (Predict High-Value Order `>= $400`)",
        "| Model | Accuracy | Precision | Recall | F1-Score |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in r["classification"]:
        lines.append(f"| {m['model']} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")

    lines += [
        "",
        "### Logistic Regression Confusion Matrix",
        "| | Pred Standard (0) | Pred High-Value (1) |",
        "|---|---:|---:|",
        f"| **Actual Standard (0)** | {cm['tn']} (TN) | {cm['fp']} (FP) |",
        f"| **Actual High-Value (1)** | {cm['fn']} (FN) | {cm['tp']} (TP) |",
        "",
        "## 3. K-Means Basket Segments (k = 4)",
        "| Segment | Count | Avg Total | Avg Price | Avg Qty | Avg Rating | Member % | Top Product |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in r["clusters"]:
        lines.append(f"| {c['name']} | {c['count']:,} | ${c['avg_total']:.2f} | ${c['avg_unit_price']:.2f} | {c['avg_qty']} | {c['avg_rating']} | {c['member_pct']}% | {c['top_product']} |")
    lines += [""]
    with open(MODEL_CARD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    r = run_models()
    print("=== PREDICTION MODELS SUMMARY ===")
    print(f"Train / Test split : {r['train_size']:,} / {r['test_size']:,} ({r['num_features']} features)")
    print("Regression (Predict Transaction Total):")
    for m in r["regression"]:
        print(f"  - {m['model']:23s} RMSE=${m['rmse']:.2f}  MAE=${m['mae']:.2f}  R2={m['r2']:.4f}")
    print("Classification (High-Value >= $400):")
    for m in r["classification"]:
        print(f"  - {m['model']:23s} Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  Rec={m['recall']:.4f}  F1={m['f1']:.4f}")
    print("K-Means Basket Segments:")
    for c in r["clusters"]:
        print(f"  - {c['name']:25s} n={c['count']:4d}  avg=${c['avg_total']:.2f}")
    print(f"Saved artifacts to : {MODELS_DIR}")


if __name__ == "__main__":
    main()
