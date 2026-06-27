# Week 2 — Mathematics Behind Machine Learning

> Linear Regression from Scratch · Gradient Descent Visualization · Mathematical Report
> 
> **Prime Innovators AI Engineering Internship — Week 2**

---

## Overview

This project implements linear regression and gradient descent **entirely from scratch using NumPy** — no scikit-learn, no ML libraries. It is structured as a mini machine learning framework, demonstrating both mathematical understanding and clean software engineering.

---

## Results

| Dataset | R² | RMSE | MAE |
|---|---|---|---|
| Student Scores (univariate) | **0.9661** | 3.34 | 2.93 |
| Housing Prices (multivariate) | **0.9664** | 15,537 | 11,769 |

---

## Visualizations

### Gradient Descent Convergence (animated)
![Cost Animation](outputs/plots/cost_animation.gif)

### Learning Rate Comparison
![Learning Rate Comparison](outputs/plots/learning_rate_comparison.png)

### 3D Cost Surface + Descent Path
![Cost Surface](outputs/plots/cost_surface_3d.png)

### Regression Line Fit
![Regression Line](outputs/plots/regression_line.png)

### Prediction vs Actual
![Prediction vs Actual](outputs/plots/prediction_vs_actual.png)

### Residual Analysis
![Residuals](outputs/plots/residuals.png)

---

## Project Structure

```
week2-ml-mathematics/
│
├── config.py                   # All hyperparameters in one place
├── main.py                     # CLI entry point
├── requirements.txt
│
├── datasets/
│   ├── synthetic/
│   │   └── housing.csv         # 200 rows, 4 features (sqft, beds, baths, age)
│   └── real/
│       └── student_scores.csv  # 50 rows, hours studied → exam score
│
├── src/
│   ├── linear_regression.py    # Core model class
│   ├── gradient_descent.py     # GradientDescent optimizer class
│   ├── preprocessing.py        # StandardScaler + train/test split
│   ├── metrics.py              # MSE, RMSE, MAE, R² (manual)
│   ├── visualization.py        # All plots and animations
│   └── utils.py                # Data loading + save/load weights
│
├── outputs/
│   ├── models/                 # Saved weights (weights.npy, bias.npy)
│   ├── plots/                  # All generated figures + GIF
│   └── predictions/
│
└── report/
    └── mathematical_report.md  # 600-word written explanation
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        main.py  (CLI)                   │
│          train │ evaluate │ predict │ visualize          │
└───────────────────────────┬─────────────────────────────┘
                            │
                ┌───────────▼───────────┐
                │      utils.py         │
                │   load_dataset()      │
                │   save/load weights   │
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │   preprocessing.py    │
                │   StandardScaler      │
                │   train_test_split    │
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │  linear_regression.py │
                │   fit()  predict()    │
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │  gradient_descent.py  │
                │     step(w, b, dw, db)│
                └───────────┬───────────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
  ┌───────────▼───────────┐  ┌────────────▼──────────┐
  │      metrics.py       │  │    visualization.py   │
  │  MSE · RMSE · MAE · R²│  │  7 plots + GIF        │
  └───────────────────────┘  └───────────────────────┘
```

**Module organization:** Each file has exactly one responsibility. `linear_regression.py` owns the model and training loop. `gradient_descent.py` owns the weight update rule — kept separate so the optimizer can be swapped without touching the model, exactly how PyTorch and TensorFlow are designed. `preprocessing.py` handles data cleaning before it reaches the model. `metrics.py` evaluates after. `visualization.py` communicates results. Nothing bleeds into anything else.

---

## Setup

```bash
git clone https://github.com/<your-username>/week2-ml-mathematics
cd week2-ml-mathematics
pip install -r requirements.txt
```

---

## Usage

```bash
# Generate both datasets
python main.py generate-data

# Train on student scores (univariate)
python main.py train --dataset real --lr 0.01 --epochs 1000

# Train on housing prices (multivariate)
python main.py train --dataset synthetic --lr 0.01 --epochs 1000

# Evaluate saved model
python main.py evaluate --dataset real

# Predict for a new input (7.5 hours studied)
python main.py predict --features "7.5" --dataset real

# Generate specific plots
python main.py visualize --dataset real --type all
python main.py visualize --dataset real --type surface
python main.py visualize --dataset real --type gif
```

---

## Key Implementation Decisions

**Why separate `gradient_descent.py`?**
Decoupling the optimizer from the model means you could swap GradientDescent for SGD or Adam without touching `linear_regression.py`. This mirrors how PyTorch and TensorFlow are designed. The name `gradient_descent.py` (not `optimizer.py`) is intentional — Week 2 is specifically about this algorithm.

**Why feature normalization?**
Without Z-score normalization, features like `sqft` (range 600–4000) dominate features like `bedrooms` (1–5), causing the cost surface to be elongated and hard to minimize. Normalization makes the surface symmetric so a single learning rate works for all weights.

**Why both synthetic and real data?**
Synthetic data lets you verify correctness — you know the true relationship. Real data tests whether the model generalizes to noise and natural variation.

---

## Mathematical Foundation

See [`report/mathematical_report.md`](report/mathematical_report.md) for a full written explanation of:
- The MSE cost function and why it is convex
- Derivation of the gradient update rule
- Why the learning rate matters (too small / too large / just right)
- Convergence behavior and what it means geometrically
- Overfitting vs underfitting discussion

---

## Technologies

| Library | Purpose |
|---|---|
| NumPy | All matrix operations, vectorized math |
| Matplotlib | Static plots, 3D surface, animations |
| Pandas | Dataset loading |
| Pillow | GIF export |

*No scikit-learn. No ML libraries. Pure NumPy implementation.*
