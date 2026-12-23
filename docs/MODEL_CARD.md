# Supermarket Sales Prediction — Model Card

## Overview
- **Dataset Split:** 80% Train (1,200) / 20% Test (300), seed `42`
- **Features Used:** 15 pre-quantity features (excludes `Quantity`, `cogs`, and `Tax 5%` to prevent leakage)
- **High-Value Order Rate (`Total >= $400`):** **33.9%**

## 1. Regression Results (Predict Transaction `Total`)
| Model | RMSE ($) | MAE ($) | R² |
|---|---:|---:|---:|
| Baseline (Mean) | $221.83 | $185.81 | -0.0011 |
| Ridge Regression | $158.42 | $122.12 | 0.4894 |
| Boosted Stumps (GBDT) | $159.20 | $122.93 | 0.4844 |

## 2. Classification Results (Predict High-Value Order `>= $400`)
| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7567 | 0.6517 | 0.5800 | 0.6138 |
| Gaussian Naive Bayes | 0.7700 | 0.6476 | 0.6800 | 0.6634 |
| KNN (k=11) | 0.7300 | 0.6338 | 0.4500 | 0.5263 |

### Logistic Regression Confusion Matrix
| | Pred Standard (0) | Pred High-Value (1) |
|---|---:|---:|
| **Actual Standard (0)** | 169 (TN) | 31 (FP) |
| **Actual High-Value (1)** | 42 (FN) | 58 (TP) |

## 3. K-Means Basket Segments (k = 4)
| Segment | Count | Avg Total | Avg Price | Avg Qty | Avg Rating | Member % | Top Product |
|---|---:|---:|---:|---:|---:|---:|---|
| Premium Bulk Buyers | 412 | $642.73 | $75.36 | 8.19 | 7.26 | 54.6% | Food and beverages |
| High-Price Light Baskets | 402 | $275.43 | $32.96 | 8.09 | 6.94 | 51.2% | Food and beverages |
| Volume Value Shoppers | 335 | $271.90 | $72.00 | 3.66 | 6.76 | 44.5% | Electronic accessories |
| Everyday Quick Stops | 351 | $117.90 | $34.45 | 3.37 | 7.63 | 54.4% | Food and beverages |
