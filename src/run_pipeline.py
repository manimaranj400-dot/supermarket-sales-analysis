"""Run the complete end-to-end Supermarket Sales Analysis pipeline."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import (
    generate_dataset,
    data_cleaning,
    analysis,
    prediction_models,
    visualizations,
    build_dashboard_html,
    build_notebook,
    capture_screenshots,
)


def main() -> None:
    print("=" * 64)
    print("  SUPERMARKET SALES ANALYSIS — FULL PIPELINE")
    print("=" * 64)
    generate_dataset.main()
    data_cleaning.main()
    analysis.main()
    prediction_models.main()
    visualizations.main()
    build_dashboard_html.main()
    build_notebook.main()
    capture_screenshots.main()
    print("=" * 64)
    print("  DONE! Launch Streamlit: streamlit run dashboard/app.py")
    print("  Or open dashboard/supermarket_dashboard.html directly!")
    print("=" * 64)


if __name__ == "__main__":
    main()
