# RL-Coursework

Reinforcement learning coursework built on [DBS-Gym](https://github.com/NevVerVer/DBS-Gym).

- `DBS-Gym/` — upstream repo (unmodified)
- `Recreation/` — reproducing the paper's results and training times
- `Contribution/` — training and evaluating our own model

## Setup

Two conda environments share the same DBS-Gym core pins, so simulated dynamics match:

```bash
mamba env create -f Recreation/environment.yml     # dbs-repro: frozen, for reproduction/timing
mamba env create -f Contribution/environment.yml   # dbs-contrib: add extra packages here
conda activate dbs-repro
```

Both set `PYTHONPATH` to `DBS-Gym/` so `from environment.env import SpatialKuramoto` works from anywhere.
