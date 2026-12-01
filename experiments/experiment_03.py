import numpy as np

from vTPU import PBit


a = PBit()
b = PBit()

weight = -3.0

a.state = 1

samples = np.array([
    b.update(weight * a.state)
    for _ in range(10_000)
])

print("Input:", a.state)
print("Output:", np.mean(samples))
print("P(B = -1):", np.mean(samples == -1))