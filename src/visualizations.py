"""Generate 10 Publication-Quality Retail Analytics Charts (PNG).

Uses Pillow (PIL) with 2x supersampled anti-aliasing in an emerald-green,
slate-charcoal, and warm-amber palette distinct from the Netflix & Titanic projects.
"""

from __future__ import annotations

import json
import math
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "supermarket_sales_cleaned.csv")
SUMMARY_PATH = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODEL_RESULTS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")

# Emerald Retail Dark Palette
BG = "#0B1412"
CARD = "#12211E"
GRID = "#223832"
TEXT = "#F0FDF9"
MUTED = "#94B3A9"
EMERALD = "#10B981"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
BLUE = "#38BDF8"
ROSE = "#F43F5E"
PURPLE = "#A78BFA"

SCALE = 2


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size * SCALE)
    return ImageFont.load_default()


def new_canvas(w: int = 1280, h: int = 760):
    img = Image.new("RGB", (w * SCALE, h * SCALE), BG)
    return img, ImageDraw.Draw(img)


def save_canvas(img: Image.Image, filename: str, w: int = 1280, h: int = 760) -> str:
    os.makedirs(CHARTS_DIR, exist_ok=True)
    out = img.resize((w, h), resample=Image.Resampling.LANCZOS)
    path = os.path.join(CHARTS_DIR, filename)
    out.save(path, format="PNG", optimize=True)
    return path


def draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, w: int = 1280) -> None:
    s = SCALE
    draw.rectangle([0, 0, w * s, 6 * s], fill=EMERALD)
    draw.rounded_rectangle([48 * s, 28 * s, 180 * s, 54 * s], radius=4 * s, fill="#059669")
    draw.text((114 * s, 41 * s), "RETAIL SALES", font=load_font(12, bold=True), fill="#FFFFFF", anchor="mm")
    draw.text((48 * s, 72 * s), title, font=load_font(28, bold=True), fill=TEXT)
    draw.text((48 * s, 110 * s), subtitle, font=load_font(14), fill=MUTED)
    draw.line([(48 * s, 138 * s), ((w - 48) * s, 138 * s)], fill=GRID, width=1 * s)


def draw_footer(draw: ImageDraw.ImageDraw, note: str, w: int = 1280, h: int = 760) -> None:
    s = SCALE
    draw.text((48 * s, (h - 26) * s), note, font=load_font(11), fill="#648279", anchor="lm")
    draw.text(((w - 48) * s, (h - 26) * s), "Source: Supermarket Sales Sample Dataset (n=1,500)", font=load_font(11), fill="#648279", anchor="rm")


def interp_color(val: float, c_low: tuple[int, int, int], c_high: tuple[int, int, int]) -> str:
    val = max(0.0, min(1.0, val))
    return f"#{int(c_low[0]+(c_high[0]-c_low[0])*val):02x}{int(c_low[1]+(c_high[1]-c_low[1])*val):02x}{int(c_low[2]+(c_high[2]-c_low[2])*val):02x}"


def chart_01_revenue_by_branch(summary: dict) -> str:
    w, h = 1280, 720
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Revenue & Performance by Branch (City)", "Total revenue share, gross income, and customer rating across all 3 branches", w)

    branches = summary["by_branch"]
    total_rev = summary["total_revenue"]
    colors = [EMERALD, BLUE, AMBER]

    cx, cy, r_out, r_in = 340 * s, 415 * s, 180 * s, 108 * s
    bbox = [cx - r_out, cy - r_out, cx + r_out, cy + r_out]
    ang = -90.0
    for i, b in enumerate(branches):
        sweep = 360.0 * (b["revenue"] / total_rev)
        draw.pieslice(bbox, start=ang, end=ang + sweep, fill=colors[i])
        ang += sweep
    draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], fill=BG)
    draw.text((cx, cy - 16 * s), f"${total_rev/1000:.0f}K", font=load_font(38, bold=True), fill=EMERALD, anchor="mm")
    draw.text((cx, cy + 26 * s), "TOTAL REVENUE", font=load_font(12, bold=True), fill=MUTED, anchor="mm")

    y = 205
    for i, b in enumerate(branches):
        pct = b["revenue"] / total_rev * 100
        col = colors[i]
        draw.rounded_rectangle([620 * s, y * s, 1210 * s, (y + 128) * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
        draw.rounded_rectangle([620 * s, y * s, 630 * s, (y + 128) * s], radius=4 * s, fill=col)
        draw.text((654 * s, (y + 24) * s), f"{b['label'].upper()}  ({pct:.1f}%)", font=load_font(15, bold=True), fill=col)
        draw.text((654 * s, (y + 52) * s), f"${b['revenue']:,.2f}", font=load_font(30, bold=True), fill=TEXT)
        draw.text((654 * s, (y + 94) * s), f"Profit: ${b['gross_income']:,.0f}  •  Tx: {b['transactions']:,}  •  Avg Rating: {b['avg_rating']}/10", font=load_font(13), fill=MUTED)
        y += 148

    draw_footer(draw, "01 • Branch Revenue Breakdown", w, h)
    return save_canvas(img, "01_revenue_by_branch.png", w, h)


def chart_02_revenue_by_product(summary: dict) -> str:
    w, h = 1280, 740
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Revenue & Rating by Product Line", "Total annual sales (USD) with average customer satisfaction rating per category", w)

    items = summary["by_product"]
    left, top, right, bottom = 290 * s, 195 * s, 1140 * s, 635 * s
    pw, ph = right - left, bottom - top
    max_v = max(x["revenue"] for x in items) * 1.15
    row_h = ph / len(items)
    bar_h = row_h * 0.56

    for i in range(6):
        val = max_v * i / 5
        xx = left + int(pw * val / max_v)
        draw.line([(xx, top), (xx, bottom)], fill=GRID, width=1 * s)
        draw.text((xx, bottom + 14 * s), f"${val/1000:.0f}K", font=load_font(11), fill=MUTED, anchor="mt")

    for i, r in enumerate(items):
        cy = int(top + (i + 0.5) * row_h)
        y0, y1 = int(cy - bar_h / 2), int(cy + bar_h / 2)
        bw = int(pw * r["revenue"] / max_v)
        col = EMERALD if i < 2 else (TEAL if i < 4 else "#1E5246")
        draw.rounded_rectangle([left, y0, left + bw, y1], radius=6 * s, fill=col)
        draw.text((left - 16 * s, cy), r["label"], font=load_font(14, bold=(i < 2)), fill=TEXT, anchor="rm")
        draw.text((left + bw + 12 * s, cy - 8 * s), f"${r['revenue']:,.0f}", font=load_font(13, bold=True), fill=TEXT, anchor="lm")
        draw.text((left + bw + 12 * s, cy + 11 * s), f"{r['units']:,} units • Rating {r['avg_rating']}", font=load_font(11), fill=AMBER if r["avg_rating"] >= 7.0 else MUTED, anchor="lm")

    draw_footer(draw, "02 • Product Line Performance", w, h)
    return save_canvas(img, "02_revenue_by_product_line.png", w, h)


def chart_03_monthly_trend(summary: dict) -> str:
    w, h = 1280, 740
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Monthly Revenue & Transaction Trend (2025)", "Full-year retail sales cadence highlighting seasonal Q4 peak performance", w)

    months = summary["by_month"]
    revs = [m["revenue"] for m in months]
    txs = [m["transactions"] for m in months]
    labels = [m["label"] for m in months]
    left, top, right, bottom = 100 * s, 210 * s, 1205 * s, 635 * s
    pw, ph = right - left, bottom - top
    y_max = math.ceil(max(revs) / 10000) * 10000

    for i in range(6):
        val = y_max * i / 5
        yy = bottom - int(ph * val / y_max)
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 14 * s, yy), f"${val/1000:.0f}K", font=load_font(11), fill=MUTED, anchor="rm")

    pts = [(left + int(pw * i / (len(revs) - 1)), bottom - int(ph * v / y_max)) for i, v in enumerate(revs)]
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).polygon([(left, bottom)] + pts + [(right, bottom)], fill=(16, 185, 129, 38))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    draw.line(pts, fill=EMERALD, width=4 * s, joint="curve")
    peak_i = int(np.argmax(revs))
    for i, (px, py) in enumerate(pts):
        col = AMBER if i == peak_i else EMERALD
        draw.ellipse([px - 6 * s, py - 6 * s, px + 6 * s, py + 6 * s], fill=col, outline=BG, width=2 * s)
        draw.text((px, bottom + 18 * s), labels[i], font=load_font(12, bold=(i == peak_i)), fill=TEXT, anchor="mt")
        draw.text((px, bottom + 38 * s), f"{txs[i]} tx", font=load_font(10), fill=MUTED, anchor="mt")

    ppx, ppy = pts[peak_i]
    draw.text((ppx, ppy - 18 * s), f"Peak: ${revs[peak_i]:,.0f}", font=load_font(13, bold=True), fill=AMBER, anchor="mb")

    draw_footer(draw, "03 • Monthly Sales Seasonality", w, h)
    return save_canvas(img, "03_monthly_revenue_trend.png", w, h)


def chart_04_payment_methods(summary: dict) -> str:
    w, h = 1280, 720
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Payment Method Revenue & Customer Rating", "Share of total transactions and satisfaction scores across payment channels", w)

    rows = summary["by_payment"]
    left, top, right, bottom = 100 * s, 210 * s, 810 * s, 610 * s
    pw, ph = right - left, bottom - top
    mx = max(r["revenue"] for r in rows) * 1.18
    cols = [EMERALD, BLUE, AMBER]
    slot_w = pw / len(rows)

    for i in range(5):
        v = mx * i / 4
        yy = bottom - int(ph * v / mx)
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 12 * s, yy), f"${v/1000:.0f}K", font=load_font(11), fill=MUTED, anchor="rm")

    for i, r in enumerate(rows):
        cx = int(left + (i + 0.5) * slot_w)
        bw = int(slot_w * 0.52)
        bh = int(ph * r["revenue"] / mx)
        draw.rounded_rectangle([cx - bw // 2, bottom - bh, cx + bw // 2, bottom], radius=8 * s, fill=cols[i])
        draw.text((cx, bottom - bh - 14 * s), f"${r['revenue']:,.0f}", font=load_font(15, bold=True), fill=TEXT, anchor="mb")
        draw.text((cx, bottom + 20 * s), r["label"], font=load_font(15, bold=True), fill=TEXT, anchor="mt")
        draw.text((cx, bottom + 44 * s), f"{r['transactions']:,} transactions", font=load_font(12), fill=MUTED, anchor="mt")

    draw.rounded_rectangle([850 * s, 210 * s, 1225 * s, 610 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((880 * s, 236 * s), "Avg Basket & Rating", font=load_font(17, bold=True), fill=TEXT)
    y = 294
    for i, r in enumerate(rows):
        draw.text((880 * s, y * s), r["label"], font=load_font(15, bold=True), fill=cols[i])
        draw.text((880 * s, (y + 26) * s), f"Avg Basket: ${r['avg_basket']:.2f}", font=load_font(13), fill=TEXT)
        draw.text((880 * s, (y + 48) * s), f"Avg Rating: {r['avg_rating']} / 10", font=load_font(13), fill=MUTED)
        y += 96

    draw_footer(draw, "04 • Payment Channel Mix", w, h)
    return save_canvas(img, "04_payment_methods.png", w, h)


def chart_05_hourly_sales(summary: dict) -> str:
    w, h = 1280, 720
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Hourly Checkout Traffic (10:00 – 20:00)", "Peak midday lunch and evening shopping windows optimize staff scheduling", w)

    hourly = summary["hourly"]
    left, top, right, bottom = 95 * s, 210 * s, 1210 * s, 615 * s
    pw, ph = right - left, bottom - top
    mx = max(x["transactions"] for x in hourly) * 1.18
    slot_w = pw / len(hourly)
    peak_h = max(hourly, key=lambda x: x["transactions"])["hour"]

    for i in range(6):
        val = int(mx * i / 5)
        yy = bottom - int(ph * val / mx)
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 12 * s, yy), str(val), font=load_font(11), fill=MUTED, anchor="rm")

    for i, r in enumerate(hourly):
        cx = int(left + (i + 0.5) * slot_w)
        bw = int(slot_w * 0.62)
        bh = int(ph * r["transactions"] / mx)
        col = AMBER if r["hour"] == peak_h else (EMERALD if r["hour"] in {13, 18, 19} else "#1E5246")
        draw.rounded_rectangle([cx - bw // 2, bottom - bh, cx + bw // 2, bottom], radius=6 * s, fill=col)
        draw.text((cx, bottom - bh - 10 * s), str(r["transactions"]), font=load_font(12, bold=True), fill=TEXT, anchor="mb")
        draw.text((cx, bottom + 18 * s), f"{r['hour']:02d}:00", font=load_font(12, bold=(r["hour"] == peak_h)), fill=TEXT, anchor="mt")

    draw_footer(draw, "05 • Store Traffic & Peak Hours", w, h)
    return save_canvas(img, "05_hourly_sales_pattern.png", w, h)


def chart_06_customer_and_gender(summary: dict) -> str:
    w, h = 1280, 720
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Revenue & Rating: Customer Type vs. Gender", "Loyalty members deliver larger average baskets and stronger satisfaction", w)

    panels = [
        (55, 620, "By Customer Type", summary["by_customer_type"], [EMERALD, BLUE]),
        (660, 1225, "By Gender", summary["by_gender"], [TEAL, AMBER]),
    ]
    for x0_p, x1_p, title, rows, cols in panels:
        draw.rounded_rectangle([x0_p * s, 185 * s, x1_p * s, 645 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
        draw.text(((x0_p + 28) * s, 212 * s), title, font=load_font(18, bold=True), fill=TEXT)
        left, right, top, bottom = (x0_p + 70) * s, (x1_p - 40) * s, 278 * s, 530 * s
        pw, ph = right - left, bottom - top
        mx = max(r["revenue"] for r in rows) * 1.18
        slot_w = pw / len(rows)
        for i, r in enumerate(rows):
            cx = int(left + (i + 0.5) * slot_w)
            bw = int(slot_w * 0.52)
            bh = int(ph * r["revenue"] / mx)
            draw.rounded_rectangle([cx - bw // 2, bottom - bh, cx + bw // 2, bottom], radius=8 * s, fill=cols[i])
            draw.text((cx, bottom - bh - 14 * s), f"${r['revenue']:,.0f}", font=load_font(15, bold=True), fill=TEXT, anchor="mb")
            draw.text((cx, bottom + 18 * s), r["label"], font=load_font(15, bold=True), fill=TEXT, anchor="mt")
            draw.text((cx, bottom + 42 * s), f"Avg Basket: ${r['avg_basket']:.2f}", font=load_font(12), fill=MUTED, anchor="mt")
            draw.text((cx, bottom + 64 * s), f"Avg Rating: {r['avg_rating']} / 10", font=load_font(12, bold=True), fill=AMBER, anchor="mt")

    draw_footer(draw, "06 • Customer Segment Comparison", w, h)
    return save_canvas(img, "06_customer_type_and_gender.png", w, h)


def chart_07_branch_product_heatmap(summary: dict) -> str:
    w, h = 1280, 740
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Branch × Product Line Revenue Heatmap", "Cross-store revenue matrix (USD) identifying top local category winners", w)

    hm = summary["branch_product_heatmap"]
    cities = hm["cities"]
    prods = hm["products"]
    mat = np.array(hm["matrix"], dtype=float)
    vmin, vmax = float(mat.min()), float(mat.max())

    left, top, right, bottom = 290 * s, 215 * s, 1170 * s, 645 * s
    cw, ch = (right - left) / len(cities), (bottom - top) / len(prods)

    for j, c in enumerate(cities):
        draw.text((int(left + (j + 0.5) * cw), top - 20 * s), c, font=load_font(16, bold=True), fill=TEXT, anchor="mb")
    for i, p in enumerate(prods):
        draw.text((left - 18 * s, int(top + (i + 0.5) * ch)), p, font=load_font(14, bold=True), fill=TEXT, anchor="rm")
        for j in range(len(cities)):
            val = mat[i, j]
            frac = (val - vmin) / max(vmax - vmin, 1.0)
            col = interp_color(frac, (18, 42, 36), (16, 185, 129))
            x0, y0 = int(left + j * cw + 5 * s), int(top + i * ch + 5 * s)
            x1, y1 = int(left + (j + 1) * cw - 5 * s), int(top + (i + 1) * ch - 5 * s)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=8 * s, fill=col)
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2), f"${val:,.0f}", font=load_font(18, bold=True), fill="#FFFFFF" if frac > 0.3 else MUTED, anchor="mm")

    draw_footer(draw, "07 • Store × Category Matrix", w, h)
    return save_canvas(img, "07_branch_product_heatmap.png", w, h)


def chart_08_day_of_week(summary: dict) -> str:
    w, h = 1280, 720
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Sales Revenue by Day of Week", "Weekend shoppers drive larger average basket sizes and higher daily totals", w)

    days = summary["by_day"]
    left, top, right, bottom = 100 * s, 210 * s, 1205 * s, 615 * s
    pw, ph = right - left, bottom - top
    mx = max(d["revenue"] for d in days) * 1.18
    slot_w = pw / len(days)

    for i in range(6):
        val = mx * i / 5
        yy = bottom - int(ph * val / mx)
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 12 * s, yy), f"${val/1000:.0f}K", font=load_font(11), fill=MUTED, anchor="rm")

    for i, d in enumerate(days):
        cx = int(left + (i + 0.5) * slot_w)
        bw = int(slot_w * 0.58)
        bh = int(ph * d["revenue"] / mx)
        is_wknd = d["label"] in {"Saturday", "Sunday"}
        col = AMBER if is_wknd else EMERALD
        draw.rounded_rectangle([cx - bw // 2, bottom - bh, cx + bw // 2, bottom], radius=7 * s, fill=col)
        draw.text((cx, bottom - bh - 12 * s), f"${d['revenue']/1000:.1f}K", font=load_font(13, bold=True), fill=TEXT, anchor="mb")
        draw.text((cx, bottom + 18 * s), d["label"][:3], font=load_font(14, bold=True), fill=AMBER if is_wknd else TEXT, anchor="mt")
        draw.text((cx, bottom + 40 * s), f"avg ${d['avg_basket']:.0f}", font=load_font(11), fill=MUTED, anchor="mt")

    draw_footer(draw, "08 • Weekly Demand Cycle", w, h)
    return save_canvas(img, "08_sales_by_day_of_week.png", w, h)


def chart_09_prediction_models(results: dict) -> str:
    w, h = 1360, 780
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Prediction Model Performance Summary", "Regression (Transaction Total $) • Classification (High-Value ≥ $400) • Confusion Matrix", w)

    # Panel 1: Actual vs Predicted scatter
    draw.rounded_rectangle([55 * s, 165 * s, 520 * s, 690 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((78 * s, 184 * s), "Actual vs. Predicted Total (Ridge)", font=load_font(15, bold=True), fill=TEXT)
    p1 = (95 * s, 222 * s, 495 * s, 610 * s)
    vmin, vmax = 0.0, 1050.0
    for t in [0, 250, 500, 750, 1000]:
        xx = p1[0] + int((p1[2] - p1[0]) * t / vmax)
        yy = p1[3] - int((p1[3] - p1[1]) * t / vmax)
        draw.line([(xx, p1[1]), (xx, p1[3])], fill=GRID, width=1 * s)
        draw.line([(p1[0], yy), (p1[2], yy)], fill=GRID, width=1 * s)
        draw.text((xx, p1[3] + 10 * s), f"${t}", font=load_font(10), fill=MUTED, anchor="mt")
        draw.text((p1[0] - 8 * s, yy), f"${t}", font=load_font(10), fill=MUTED, anchor="rm")
    draw.line([(p1[0], p1[3]), (p1[2], p1[1])], fill=AMBER, width=2 * s)
    for pt in results["scatter_points"]:
        ax = min(max(pt["actual"], vmin), vmax)
        px = min(max(pt["predicted"], vmin), vmax)
        xx = p1[0] + int((p1[2] - p1[0]) * ax / vmax)
        yy = p1[3] - int((p1[3] - p1[1]) * px / vmax)
        draw.ellipse([xx - 4 * s, yy - 4 * s, xx + 4 * s, yy + 4 * s], fill=EMERALD if pt["member"] else BLUE)
    rm = results["regression"][1]
    draw.text((78 * s, 650 * s), f"RMSE: ${rm['rmse']:.2f}   MAE: ${rm['mae']:.2f}   R²: {rm['r2']:.4f}", font=load_font(12, bold=True), fill=AMBER)

    # Panel 2: Classification metrics
    draw.rounded_rectangle([545 * s, 165 * s, 965 * s, 690 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((570 * s, 184 * s), "High-Value Classifier (≥ $400)", font=load_font(15, bold=True), fill=TEXT)
    y0 = 240
    for m in results["classification"]:
        draw.text((570 * s, y0 * s), m["model"], font=load_font(13, bold=True), fill=TEXT)
        for lbl, key, col, off in [("Accuracy", "accuracy", BLUE, 28), ("Precision", "precision", TEAL, 58), ("Recall", "recall", AMBER, 88), ("F1-Score", "f1", EMERALD, 118)]:
            v = m[key]
            draw.text((570 * s, (y0 + off + 8) * s), lbl, font=load_font(11), fill=MUTED, anchor="lm")
            bx0, bx1 = 655 * s, 900 * s
            draw.rounded_rectangle([bx0, (y0 + off) * s, bx1, (y0 + off + 16) * s], radius=4 * s, fill="#1E352F")
            draw.rounded_rectangle([bx0, (y0 + off) * s, bx0 + int((bx1 - bx0) * v), (y0 + off + 16) * s], radius=4 * s, fill=col)
            draw.text((908 * s, (y0 + off + 8) * s), f"{v:.2f}", font=load_font(11, bold=True), fill=TEXT, anchor="lm")
        y0 += 148

    # Panel 3: Confusion matrix + Regression leaderboard
    draw.rounded_rectangle([990 * s, 165 * s, 1310 * s, 435 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((1015 * s, 184 * s), "Confusion Matrix (Logistic)", font=load_font(15, bold=True), fill=TEXT)
    cm = results["classification"][0]["confusion_matrix"]
    cw, ch = 112 * s, 82 * s
    ox, oy = 1068 * s, 240 * s
    for cx_i, cy_i, tag, val, bg in [(0, 0, "TN", cm["tn"], "#0C4A6E"), (1, 0, "FP", cm["fp"], "#7F1D1D"), (0, 1, "FN", cm["fn"], "#7F1D1D"), (1, 1, "TP", cm["tp"], "#065F46")]:
        x0, y0_c = ox + cx_i * (cw + 8 * s), oy + cy_i * (ch + 8 * s)
        draw.rounded_rectangle([x0, y0_c, x0 + cw, y0_c + ch], radius=8 * s, fill=bg)
        draw.text((x0 + cw // 2, y0_c + 28 * s), str(val), font=load_font(22, bold=True), fill=TEXT, anchor="mm")
        draw.text((x0 + cw // 2, y0_c + 58 * s), tag, font=load_font(11, bold=True), fill="#CBD5E1", anchor="mm")

    draw.rounded_rectangle([990 * s, 455 * s, 1310 * s, 690 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((1015 * s, 475 * s), "Regression Leaderboard", font=load_font(15, bold=True), fill=TEXT)
    yy = 520
    for m in results["regression"]:
        short = m["model"].replace("Boosted Stumps (GBDT)", "Boosted Stumps")
        draw.text((1015 * s, yy * s), short, font=load_font(12, bold=True), fill=TEXT)
        draw.text((1015 * s, (yy + 20) * s), f"RMSE ${m['rmse']:.1f} • MAE ${m['mae']:.1f} • R² {m['r2']:.3f}", font=load_font(11), fill=AMBER if m["r2"] > 0.3 else MUTED)
        yy += 54

    draw_footer(draw, "09 • Machine Learning Evaluation (80/20 Split)", w, h)
    return save_canvas(img, "09_prediction_model_performance.png", w, h)


def chart_10_correlation_heatmap(summary: dict) -> str:
    w, h = 1280, 780
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Feature Correlation Matrix", "Pearson correlations across pricing, basket size, income, rating & timing", w)

    cm = summary["corr_matrix"]
    cols = cm["columns"]
    mat = np.array(cm["values"], dtype=float)
    n = len(cols)
    left, top, right, bottom = 195 * s, 210 * s, 1095 * s, 680 * s
    cw, ch = (right - left) / n, (bottom - top) / n

    for i in range(n):
        draw.text((left - 14 * s, int(top + (i + 0.5) * ch)), cols[i], font=load_font(12, bold=True), fill=TEXT, anchor="rm")
        draw.text((int(left + (i + 0.5) * cw), top - 16 * s), cols[i], font=load_font(10, bold=True), fill=MUTED, anchor="mb")
        for j in range(n):
            v = mat[i, j]
            col = interp_color(v, (22, 42, 36), (16, 185, 129)) if v >= 0 else interp_color(-v, (22, 42, 36), (244, 63, 94))
            x0, y0 = int(left + j * cw + 3 * s), int(top + i * ch + 3 * s)
            x1, y1 = int(left + (j + 1) * cw - 3 * s), int(top + (i + 1) * ch - 3 * s)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=5 * s, fill=col)
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2), f"{v:+.2f}", font=load_font(12, bold=True), fill="#FFFFFF" if abs(v) > 0.3 else TEXT, anchor="mm")

    lx, ly0, ly1 = 1130 * s, 245 * s, 645 * s
    for k in range(60):
        frac = 1.0 - (k / 59.0) * 2.0
        col = interp_color(frac, (22, 42, 36), (16, 185, 129)) if frac >= 0 else interp_color(-frac, (22, 42, 36), (244, 63, 94))
        yy0 = int(ly0 + (ly1 - ly0) * k / 60)
        yy1 = int(ly0 + (ly1 - ly0) * (k + 1) / 60) + 1
        draw.rectangle([lx, yy0, lx + 24 * s, yy1], fill=col)
    draw.text((lx + 34 * s, ly0), "+1.0", font=load_font(11, bold=True), fill=TEXT, anchor="lm")
    draw.text((lx + 34 * s, (ly0 + ly1) // 2), "0.0", font=load_font(11), fill=MUTED, anchor="lm")
    draw.text((lx + 34 * s, ly1), "-1.0", font=load_font(11, bold=True), fill=TEXT, anchor="lm")

    draw_footer(draw, "10 • Correlation Analysis", w, h)
    return save_canvas(img, "10_correlation_heatmap.png", w, h)


def generate_all_charts() -> list[str]:
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    results = json.load(open(MODEL_RESULTS_PATH, encoding="utf-8"))
    return [
        chart_01_revenue_by_branch(summary),
        chart_02_revenue_by_product(summary),
        chart_03_monthly_trend(summary),
        chart_04_payment_methods(summary),
        chart_05_hourly_sales(summary),
        chart_06_customer_and_gender(summary),
        chart_07_branch_product_heatmap(summary),
        chart_08_day_of_week(summary),
        chart_09_prediction_models(results),
        chart_10_correlation_heatmap(summary),
    ]


def main() -> None:
    paths = generate_all_charts()
    print(f"Generated {len(paths)} PNG charts in {CHARTS_DIR}:")
    for p in paths:
        print(f"  - {os.path.basename(p)} ({os.path.getsize(p)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
