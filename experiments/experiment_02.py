import numpy as np
import matplotlib.pyplot as plt

from vTPU import PBit


rng = np.random.default_rng(42)

a = PBit(rng=rng)
b = PBit(rng=rng)

weight = 1.0

num_samples = 10_000
burn_in = 100

history = []

for step in range(num_samples + burn_in):

    a.update(
        interaction=weight * b.state
    )

    b.update(
        interaction=weight * a.state
    )

    if step >= burn_in:
        history.append([
            a.state,
            b.state
        ])


history = np.array(history)

states_a = history[:, 0]
states_b = history[:, 1]

agreement = np.mean(states_a == states_b)

correlation = np.mean(states_a * states_b)

print("Agreement:", agreement)
print("Spin correlation:", correlation)

print("P(A = +1):", np.mean(states_a == 1))
print("P(B = +1):", np.mean(states_b == 1))


fig, axes = plt.subplots(2, 1, figsize=(12, 5))

axes[0].step(np.arange(100), states_a[:100], where="post")
axes[0].set_ylabel("PBit A")
axes[0].set_yticks([-1, 1])

axes[1].step(np.arange(100), states_b[:100], where="post")
axes[1].set_ylabel("PBit B")
axes[1].set_yticks([-1, 1])
axes[1].set_xlabel("Iteration")

plt.tight_layout()
plt.savefig("experiment_02.png", dpi=150)
plt.close()