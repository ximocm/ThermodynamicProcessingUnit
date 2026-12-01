# Thermodynamic Processing Unit (vTPU)

Probabilistic computing experiments in Python: p-bits (probabilistic bits) with
Boltzmann dynamics and a thermodynamic classifier prototype.

## Installation

```bash
python -m venv .thermo
.thermo/bin/pip install -r requirements.txt
.thermo/bin/pip install -e .
```

## Usage

```python
import numpy as np
from vTPU import PBit

rng = np.random.default_rng(42)
pbit = PBit(bias=1.0, temperature=1.0, rng=rng)

pbit.probability()            # P(state = +1) under the Boltzmann distribution
pbit.update()                 # sample a new state: +1 or -1
pbit.update(interaction=0.5)  # coupled p-bit driven by a local field
```

## Experiments

```bash
.thermo/bin/python experiments/experiment_01.py  # single p-bit: theoretical vs observed probability
.thermo/bin/python experiments/experiment_02.py  # two coupled p-bits: agreement and spin correlation
.thermo/bin/python experiments/experiment_03.py  # one-way coupling: B driven by A through a weight
```

Each experiment prints statistics and saves a plot (`experiment_0X.png`) in the
current directory.

## Project structure

- `vTPU/` — the package: `PBit`, a bistable probabilistic bit with Boltzmann dynamics.
- `experiments/` — runnable simulations.
- `docs/` — early prototypes (`ThermodynamicClassifier`, `Network`) and reference material.
- `pyproject.toml` — makes `vTPU` installable (`pip install -e .`).
