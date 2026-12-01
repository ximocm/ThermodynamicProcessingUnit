import numpy as np


class PBit:

    def __init__(
        self,
        bias=0.0,
        temperature=1.0,
        rng=None
    ):
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                "Temperature must be finite and positive."
            )

        self.bias = float(bias)
        self.temperature = float(temperature)

        self.rng = (
            np.random.default_rng()
            if rng is None
            else rng
        )

        self.state = int(self.rng.choice([-1, 1]))


    def local_field(self, interaction=0.0):
        return self.bias + interaction


    def probability(self, interaction=0.0):
        field = self.local_field(interaction)

        x = 2 * field / self.temperature

        if x >= 0:
            return float(1 / (1 + np.exp(-x)))

        z = np.exp(x)

        return float(z / (1 + z))


    def update(self, interaction=0.0):
        probability = self.probability(interaction)

        self.state = (
            1 if self.rng.random() < probability else -1
        )

        return self.state