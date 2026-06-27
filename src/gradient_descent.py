class GradientDescent:
    """
    Batch gradient descent optimizer.

    Update rule:
        w = w - alpha * dJ/dw
        b = b - alpha * dJ/db
    """

    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def step(self, weights, bias, dw, db):
        weights = weights - self.learning_rate * dw
        bias    = bias    - self.learning_rate * db
        return weights, bias
