import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.linear_regression import LinearRegression
from src.preprocessing import StandardScaler, train_test_split
from src.gradient_descent import GradientDescent
from src.metrics import r2_score, mean_squared_error


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------

def make_linear_data(n=100, w=3.0, b=5.0, noise=0.1, seed=0):
    np.random.seed(seed)
    X = np.random.randn(n, 1)
    y = X[:, 0] * w + b + np.random.randn(n) * noise
    return X, y


# ---------------------------------------------------------------
# GradientDescent
# ---------------------------------------------------------------

def test_gradient_descent_step_reduces_params():
    gd = GradientDescent(learning_rate=0.1)
    w, b = np.array([2.0]), 1.0
    dw, db = np.array([1.0]), 0.5
    w2, b2 = gd.step(w, b, dw, db)
    assert w2[0] < w[0], "weight should decrease when gradient is positive"
    assert b2 < b,       "bias should decrease when gradient is positive"
    print("  PASS  test_gradient_descent_step_reduces_params")


# ---------------------------------------------------------------
# StandardScaler
# ---------------------------------------------------------------

def test_scaler_zero_mean_unit_std():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)
    assert abs(X_norm.mean(axis=0)[0]) < 1e-9, "mean should be ~0"
    assert abs(X_norm.std(axis=0)[0] - 1.0) < 1e-9, "std should be ~1"
    print("  PASS  test_scaler_zero_mean_unit_std")


def test_scaler_inverse_round_trips():
    X = np.array([[100.0], [200.0], [300.0]])
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)
    X_back = scaler.inverse_transform(X_norm)
    assert np.allclose(X, X_back), "inverse_transform should recover original values"
    print("  PASS  test_scaler_inverse_round_trips")


# ---------------------------------------------------------------
# LinearRegression
# ---------------------------------------------------------------

def test_model_fits_perfect_line():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([2.0, 4.0, 6.0, 8.0])   # y = 2x, no noise
    model = LinearRegression(learning_rate=0.1, iterations=2000, log_interval=9999)
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    assert r2 > 0.999, f"R² should be >0.999 on noise-free data, got {r2:.4f}"
    print(f"  PASS  test_model_fits_perfect_line  (R²={r2:.4f})")


def test_cost_history_decreases():
    X, y = make_linear_data()
    model = LinearRegression(learning_rate=0.05, iterations=500, log_interval=9999)
    model.fit(X, y)
    assert model.cost_history[0] > model.cost_history[-1], "cost must decrease over training"
    print("  PASS  test_cost_history_decreases")


def test_cost_history_length():
    X, y = make_linear_data()
    iters = 300
    model = LinearRegression(learning_rate=0.01, iterations=iters, log_interval=9999)
    model.fit(X, y)
    assert len(model.cost_history) == iters, "cost_history length should equal iterations"
    print("  PASS  test_cost_history_length")


def test_model_generalizes():
    X, y = make_linear_data(n=200, noise=0.5)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    model = LinearRegression(learning_rate=0.05, iterations=1000, log_interval=9999)
    model.fit(X_train, y_train)
    r2_test = r2_score(y_test, model.predict(X_test))
    assert r2_test > 0.9, f"R² on test set should be >0.9, got {r2_test:.4f}"
    print(f"  PASS  test_model_generalizes  (R²={r2_test:.4f})")


def test_multivariate_regression():
    np.random.seed(42)
    n = 150
    X = np.random.randn(n, 3)
    y = 2 * X[:, 0] - 1.5 * X[:, 1] + 3 * X[:, 2] + np.random.randn(n) * 0.2
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = LinearRegression(learning_rate=0.05, iterations=1000, log_interval=9999)
    model.fit(X_train, y_train)
    r2 = r2_score(y_test, model.predict(X_test))
    assert r2 > 0.95, f"Multivariate R² should be >0.95, got {r2:.4f}"
    print(f"  PASS  test_multivariate_regression  (R²={r2:.4f})")


# ---------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------

def test_mse_zero_on_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert mean_squared_error(y, y) == 0.0
    print("  PASS  test_mse_zero_on_perfect_prediction")


def test_r2_one_on_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_score(y, y) == 1.0
    print("  PASS  test_r2_one_on_perfect_prediction")


# ---------------------------------------------------------------
# Runner
# ---------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_gradient_descent_step_reduces_params,
        test_scaler_zero_mean_unit_std,
        test_scaler_inverse_round_trips,
        test_model_fits_perfect_line,
        test_cost_history_decreases,
        test_cost_history_length,
        test_model_generalizes,
        test_multivariate_regression,
        test_mse_zero_on_perfect_prediction,
        test_r2_one_on_perfect_prediction,
    ]

    print(f"\n{'='*50}")
    print(f"  Running {len(tests)} tests")
    print(f"{'='*50}\n")

    passed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")

    print(f"\n{'='*50}")
    print(f"  {passed}/{len(tests)} passed")
    print(f"{'='*50}\n")
