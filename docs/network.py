from vTPU import ThermodynamicClassifier


class Network:

    def __init__(self):

        self.processor = ThermodynamicClassifier(
            inputs=64,
            outputs=10,
            temperature=1.0,
            seed=42
        )

    def train(self, X, y, epochs=1200, lr=0.5):

        self.processor.fit(X, y, epochs, lr)

    def predict(self, X):

        return self.processor.predict(X)

    def probabilities(self, X):

        return self.processor.probabilities(X)