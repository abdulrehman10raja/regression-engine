import numpy as np


class StandardScaler:
    """
    Z-score normalization: X_norm = (X - mean) / std

    Why we need this:
    Without normalization, features like sqft (600-4000) dominate features
    like bedrooms (1-5). The cost surface becomes elongated, and a single
    learning rate cannot work well for all weights simultaneously.
    """

    def __init__(self):
        self.mean_ = None
        self.std_  = None

    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.std_  = np.std(X, axis=0)
        self.std_[self.std_ == 0] = 1   # avoid division by zero
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        return (X * self.std_) + self.mean_


def train_test_split(X, y, test_size=0.2, random_seed=42):
    np.random.seed(random_seed)
    m       = len(y)
    indices = np.random.permutation(m)
    n_test  = int(m * test_size)
    return (
        X[indices[n_test:]], X[indices[:n_test]],
        y[indices[n_test:]], y[indices[:n_test]],
    )
