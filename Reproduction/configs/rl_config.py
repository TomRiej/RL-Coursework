import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class RLConfig:
    seed:               int   = 0

    # Directories
    log_dir:            str   = "Reproduction/logs/"
    tb_dir:             str   = "Reproduction/logs/tensorboard/"
    model_dir:          str   = "Contribution/models/"

    # Training params
    total_timesteps:    int   = 2_400_000

    # Evaluation params
    n_eval_envs:        int   = 5
    episodes_per_env:   int   = 2
    paper_eval_seed:    int   = 228                     # The paper uses this seed

    # Baseline params
    hf_dbs_amplitude:   float = 1.0                     # [-1,1] scaled to dbs action bounds: i.e. 1.0 = 5.0 V
    dbs_off_bbpow_mean: float = 0.012533075525314654    # DBS-off beta band power mean [units]
    dbs_off_bbpow_std:  float = 0.0028098064659881823   # DBS-off beta band power std
    hf_dbs_energy_mean: float = 5555.00                 # HF-DBS stimulation energy mean
