import numpy as np
from src.gradient_descent import GradientDescent


class LinearRegression:
    """
    Univariate and multivariate linear regression via batch gradient descent.

    Model:  y_hat = X @ w + b
    Cost:   J(w,b) = (1/2m) * sum((y_hat - y)^2)    [MSE, factor 1/2 for clean derivatives]
    """

    def __init__(self, learning_rate=0.01, iterations=1000, log_interval=100):
        self.learning_rate = learning_rate
        self.iterations    = iterations
        self.log_interval  = log_interval
        self.weights       = None
        self.bias          = None
        self.cost_history  = []
        self._optimizer    = GradientDescent(learning_rate)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X, y):
        m, n = X.shape
        self.weights = np.zeros(n)   # initialize at origin
        self.bias    = 0.0
        self.cost_history = []

        for i in range(self.iterations):
            y_hat = self._forward(X)

            # MSE cost: J = (1/2m) * ||y_hat - y||^2
            cost  = (1 / (2 * m)) * np.sum((y_hat - y) ** 2)
            self.cost_history.append(cost)

            # Partial derivatives of J w.r.t. w and b
            # dJ/dw = (1/m) * X^T (y_hat - y)
            # dJ/db = (1/m) * sum(y_hat - y)
            error = y_hat - y
            dw = (1 / m) * (X.T @ error)
            db = (1 / m) * np.sum(error)

            self.weights, self.bias = self._optimizer.step(
                self.weights, self.bias, dw, db
            )

            if (i + 1) % self.log_interval == 0:
                print(f"  Epoch {i+1:>5}/{self.iterations}  |  cost = {cost:.6f}")

        print(f"\n  Training complete. Final cost: {self.cost_history[-1]:.6f}")
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _forward(self, X):
        return X @ self.weights + self.bias

    def predict(self, X):
        return self._forward(X)
