import numpy as np
import matplotlib.pyplot as plt

from vTPU import PBit


rng = np.random.default_rng(42)

pbit = PBit(
    bias=1.0,
    temperature=1.0,
    rng=rng
)

num_samples = 10_000

states = np.array([
    pbit.update()
    for _ in range(num_samples)
])

print("Theoretical probability:", pbit.probability())
print("Observed probability:", np.mean(states == 1))
print("Mean state:", np.mean(states))


plt.figure(figsize=(12, 4))
plt.step(np.arange(100), states[:100], where="post")
plt.yticks([-1, 1])
plt.xlabel("Iteration")
plt.ylabel("State")
plt.title("PBit state evolution")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("experiment_01.png", dpi=150)
plt.close()