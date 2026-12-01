import numpy as np

class ThermodynamicClassifier:

    def __init__(
            self,
            inputs = 64,
            outputs = 0,
            temperature = 1.0,
            seed = 42
    ):
        self.rng = np.random.default_rng(seed)

        self.inputs = inputs
        self.outputs = outputs
        self.temperature = temperature

        self.W = self.rng.normal(
            0, 0.1, (inputs, outputs)
        )

        self.bias = np.zeros(outputs)

    def energy(self, X):
        """Energy associated to each result."""
        X = np.atleast_2d(X)
        return -(X @ self.W + self.bias)

    def probabilities(self, X, temperature = None):
        """Boltzmann distribution."""
        T = (
            self.temperature
            if temperature is None
            else temperature
        )

        if T <= 0:
            raise ValueError("T debe ser positiva")

        E = self.energy(X)

        z = -E / T
        z -= np.max(z, axis = 1, keepdims = True)

        p = np.exp(z)

        return p / p.sum(axis = 1, keepdims = True)

    def sample(self, X, cycles = 500):
        """Simulate multiple sample cycles"""
        probabilities = self.probabilities(X)

        counts = np.array([
            self.rng.multinomial(cycles, p)
            for p in probabilities
        ])

        return counts / cycles

    def predict(self, X, cycles = 500):
        """Predict most probable number"""
        states = self.sample(X, cycles)

        return np.argmax(states, axis = 1)

    def fit(self, X, y, epochs = 1200, lr = 0.5):
        """Learn system connections"""

        Y = np.eye(self.outputs)[y]

        for epoch in range(epochs):

            P = self.probabilities(
                X, temperature = 1.0
            )

            error = (P - Y) / len(X)

            self.W -= lr * (X.T @ error)

            self.bias -= lr * error.sum(axis=0)

        return self
