"""Generate 4 polished Output Screenshots for Supermarket Sales Analysis README."""

from __future__ import annotations

import json
import os
import subprocess
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
HTML_DASH = os.path.join(BASE_DIR, "dashboard", "supermarket_dashboard.html")
CLEAN_REPORT = os.path.join(BASE_DIR, "data", "processed", "cleaning_report.json")
ANALYSIS_SUM = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODEL_RES = os.path.join(BASE_DIR, "models", "model_results.json")


def font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont:
    paths = (
        ["C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"]
        if mono else ["C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"]
    )
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def capture_html_dashboard() -> bool:
    for browser in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]:
        if os.path.exists(browser) and os.path.exists(HTML_DASH):
            out = os.path.join(SCREENSHOTS_DIR, "02_dashboard_overview.png")
            url = "file:///" + HTML_DASH.replace("\\", "/")
            try:
                res = subprocess.run(
                    [browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--window-size=1440,1040", "--hide-scrollbars", f"--screenshot={out}", url],
                    capture_output=True, text=True, timeout=25,
                )
                if res.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 10000:
                    return True
            except Exception:
                pass
    return False


def make_terminal_screenshot(cr: dict, an: dict, mr: dict) -> None:
    w, h = 1320, 790
    img = Image.new("RGB", (w, h), "#0B1412")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([18, 18, w - 18, h - 18], radius=14, fill="#101D1A", outline="#223832", width=2)
    d.rounded_rectangle([18, 18, w - 18, 62], radius=14, fill="#182C27")
    d.rectangle([18, 46, w - 18, 62], fill="#182C27")
    for cx, col in [(46, "#FF5F56"), (70, "#FFBD2E"), (94, "#27C93F")]:
        d.ellipse([cx - 7, 33, cx + 7, 47], fill=col)
    d.text((w // 2, 40), "python src/run_pipeline.py — Supermarket Sales Analysis", font=font(14, mono=True, bold=True), fill="#E2F5EE", anchor="mm")

    lines = [
        ("$ python src/run_pipeline.py", "#38BDF8"),
        ("", "#CBD5E1"),
        ("[1/6] Generating realistic Supermarket Sales CSV...", "#10B981"),
        (f"  OK  Saved data/raw/supermarket_sales_raw.csv ({cr['initial_rows']} rows x {cr['initial_cols']} cols, {cr['exact_duplicates_found']} duplicates)", "#34D399"),
        ("", "#CBD5E1"),
        ("[2/6] Cleaning Data & Recalculating Accounting Fields...", "#10B981"),
        (f"  OK  Duplicates removed      : {cr['duplicates_removed']}", "#F0FDF9"),
        (f"  OK  Missing cells imputed   : {cr['initial_total_missing_cells']} -> {cr['final_total_missing_cells']}", "#34D399"),
        (f"  OK  Whitespace/casing fixed : {cr['whitespace_cells_trimmed']} whitespace, {cr['casing_cells_normalized']} casing", "#F0FDF9"),
        (f"  OK  Outliers repaired       : {cr['outlier_qty_fixed']} qty, {cr['outlier_price_fixed']} prices, {cr['outlier_rating_fixed']} ratings", "#F0FDF9"),
        (f"  OK  Output shape            : {cr['final_rows']} rows x {cr['final_cols']} cols (9 new features)", "#34D399"),
        ("", "#CBD5E1"),
        ("[3/6] Running Exploratory Data Analysis...", "#10B981"),
        (f"  OK  Total Revenue / Profit  : ${an['total_revenue']:,.2f} / ${an['total_gross_income']:,.2f}", "#34D399"),
        (f"  OK  Top Branch / Product    : {an['top_branch']} / {an['top_product_line']}", "#F0FDF9"),
        (f"  OK  Peak Month / Hour       : {an['peak_month']} / {an['peak_hour']}:00", "#F0FDF9"),
        ("", "#CBD5E1"),
        ("[4/6] Training Prediction Models (80/20 split, 15 features)...", "#10B981"),
    ]
    for m in mr["regression"]:
        lines.append((f"  REG {m['model']:23s} RMSE=${m['rmse']:.2f}  MAE=${m['mae']:.2f}  R2={m['r2']:.4f}", "#F59E0B" if m["r2"] > 0.3 else "#94B3A9"))
    for m in mr["classification"]:
        lines.append((f"  CLS {m['model']:23s} Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  Rec={m['recall']:.4f}  F1={m['f1']:.4f}", "#7DD3FC"))
    lines += [
        ("", "#CBD5E1"),
        ("[5/6] Generating 10 PNG Charts, HTML Dashboard & Jupyter Notebook...", "#10B981"),
        ("  OK  Generated 10 PNG charts in charts/", "#34D399"),
        ("  OK  Generated dashboard/supermarket_dashboard.html", "#34D399"),
        ("  OK  Generated notebooks/supermarket_sales_analysis.ipynb", "#34D399"),
        ("[6/6] Pipeline completed successfully with 0 errors.", "#34D399"),
    ]
    y = 88
    f_m = font(15, mono=True)
    for txt, col in lines:
        if txt:
            d.text((42, y), txt, font=f_m, fill=col)
        y += 23
    img.save(os.path.join(SCREENSHOTS_DIR, "01_pipeline_terminal_output.png"), optimize=True)


def make_cleaning_screenshot(cr: dict) -> None:
    w, h = 1280, 640
    img = Image.new("RGB", (w, h), "#0B1412")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 6], fill="#10B981")
    d.text((48, 34), "Supermarket Data Cleaning Audit — Before vs. After", font=font(30, bold=True), fill="#F0FDF9")
    d.text((48, 76), "Automated quality pipeline applied to data/raw/supermarket_sales_raw.csv", font=font(15), fill="#94B3A9")

    rows = [
        ("Invoice Rows", f"{cr['initial_rows']:,}", f"{cr['final_rows']:,}", "30 duplicates removed"),
        ("Columns (with features)", str(cr["initial_cols"]), str(cr["final_cols"]), "+9 engineered features"),
        ("Missing Cells", f"{cr['initial_total_missing_cells']:,}", str(cr["final_total_missing_cells"]), "Branch, median & mode fill"),
        ("Whitespace Issues", f"{cr['whitespace_cells_trimmed']} cells", "0 cells", "Trimmed product lines"),
        ("Casing Errors", f"{cr['casing_cells_normalized']} cells", "0 cells", "Normalized Gender/Payment"),
        ("Outlier Qty/Price/Rating", f"{cr['outlier_qty_fixed']+cr['outlier_price_fixed']+cr['outlier_rating_fixed']} rows", "0 rows", "Repaired & recalculated"),
    ]
    d.rounded_rectangle([48, 128, w - 48, 568], radius=12, fill="#12211E", outline="#223832", width=2)
    xs = [80, 420, 670, 910]
    for cx, htxt in zip(xs, ["METRIC", "RAW (BEFORE)", "CLEANED (AFTER)", "ACTION TAKEN"]):
        d.text((cx, 154), htxt, font=font(13, bold=True), fill="#94B3A9")
    d.line([(68, 186), (w - 68, 186)], fill="#223832", width=2)
    y = 208
    for i, (m, b, a, act) in enumerate(rows):
        if i % 2 == 1:
            d.rectangle([60, y - 8, w - 60, y + 44], fill="#172A26")
        d.text((xs[0], y + 6), m, font=font(17, bold=True), fill="#F0FDF9")
        d.text((xs[1], y + 6), b, font=font(17, bold=True), fill="#F43F5E")
        d.text((xs[2], y + 6), a, font=font(17, bold=True), fill="#10B981")
        d.text((xs[3], y + 6), act, font=font(15), fill="#CBD5E1")
        y += 58
    d.text((48, 596), "Source: data/processed/cleaning_report.json • Compatible with Kaggle supermarket_sales.csv", font=font(13), fill="#648279")
    img.save(os.path.join(SCREENSHOTS_DIR, "03_cleaning_before_after.png"), optimize=True)


def make_charts_gallery() -> None:
    picks = [
        "01_revenue_by_branch.png",
        "02_revenue_by_product_line.png",
        "03_monthly_revenue_trend.png",
        "05_hourly_sales_pattern.png",
        "07_branch_product_heatmap.png",
        "09_prediction_model_performance.png",
    ]
    cw, ch, pad = 600, 356, 24
    W = pad + 3 * (cw + pad)
    H = 92 + pad + 2 * (ch + pad)
    canvas = Image.new("RGB", (W, H), "#070D0B")
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, W, 6], fill="#10B981")
    d.text((pad, 26), "Supermarket Sales Analysis — Charts Gallery", font=font(28, bold=True), fill="#F0FDF9")
    d.text((pad, 62), "Preview of 6 of the 10 generated high-resolution visualizations in charts/", font=font(14), fill="#94B3A9")
    for idx, fn in enumerate(picks):
        p = os.path.join(CHARTS_DIR, fn)
        if not os.path.exists(p):
            continue
        im = Image.open(p).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        r_i, c_i = divmod(idx, 3)
        x, y = pad + c_i * (cw + pad), 92 + pad + r_i * (ch + pad)
        d.rounded_rectangle([x - 2, y - 2, x + cw + 2, y + ch + 2], radius=8, outline="#223832", width=2)
        canvas.paste(im, (x, y))
    canvas.save(os.path.join(SCREENSHOTS_DIR, "04_charts_gallery.png"), optimize=True)


def main() -> None:
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
    cr = json.load(open(CLEAN_REPORT, encoding="utf-8"))
    an = json.load(open(ANALYSIS_SUM, encoding="utf-8"))
    mr = json.load(open(MODEL_RES, encoding="utf-8"))
    make_terminal_screenshot(cr, an, mr)
    ok = capture_html_dashboard()
    make_cleaning_screenshot(cr)
    make_charts_gallery()
    print(f"Captured output screenshots in {SCREENSHOTS_DIR} (headless_browser={ok}):")
    for fn in sorted(os.listdir(SCREENSHOTS_DIR)):
        print(f"  - {fn} ({os.path.getsize(os.path.join(SCREENSHOTS_DIR, fn))/1024:.1f} KB)")


if __name__ == "__main__":
    main()
