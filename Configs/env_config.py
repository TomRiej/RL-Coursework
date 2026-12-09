from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from environment.utils import generate_w0_with_locus


def default(value):
    """Mutable default for a dataclass field: each instance gets its own copy."""
    return field(default_factory=lambda: deepcopy(value))

@dataclass(frozen=True)
class EnvConfig:
    """
    Parameters for the SpatialKuramoto environment.
    The environment expects a dict: pass `dataclasses.asdict(cfg)` to it.
    List fields use default() so every instance gets its own copy.
    """
    # ----------------------------------------------------------------------
    # My Modifications
    # ----------------------------------------------------------------------
    rand_seed:                 int | None = None                  # setup in get_env_*_params
    bbpow_mean:                float      = 0.003105
    bbpow_threshold:           float      = 0.5 * bbpow_mean
    beta_band:                 list       = default([12.5, 21])
    reward_weights:            list       = default([8_000, 1])


    # ----------------------------------------------------------------------
    # Unchanged
    # ----------------------------------------------------------------------

    verbose:                   int        = 1                     # what is 1 what is 0?

    # Environment parameters (Unchanged)
    model_type:                str        = '2dspatial'
    K:                         float      = 0.52                  # TODO: what is this?
    num_oscillators:           int        = 512                   # number of oscillators in Kuramoto model
    grid_size:                 list       = default([8, 8, 8])    # grid size for 2dspatial model

    w0:                        Any        = None                  # [rad/sec] TODO: check this unit? Setup in get_env_*_params
    wmuL:                      float      = 17                    # [Hz]
    wsdL:                      float      = 1                     # [Hz]
    neur_coords:               Any        = None                  # Setup in get_env_*_params
    neur_grid:                 Any        = None                  # Setup in get_env_*_params
    coord_modif:               float      = 0.1                   # TODO: what is this?
    spatial_kernel:            str        = 'cos'                 # cosine kernel for spatial degradation
    wavelet_amp:               float      = 1.0                   # [mV] TODO: check unit?
    wavelet_steepness:         float      = 0.6                   # [] TODO: check unit?

    # aDBS (RL agent) parameters (Unchanged)
    elec_coords:               list       = default([[4, 3, 4]])  # stimulation contact coordinates
    rec_coords:                list       = default([[1, 1, 1]])  # recording contact coordinates
    directed_stimulation:      bool       = False
    conduct_modifier:          float      = 0.1                   # the bigger, the less is kernel TODO: what is this?
    recording_kernel:          str        = 'naive'               # TODO: what is this?
    locus_size:                float      = 0.55                  # TODO: which unit?
    locus_center:              list       = default([4, 4, 4])    # beta locus centre coordinates

    # The paper calls these IRL parameters (Unchanged)
    transient_state_len:       float      = 200.                  # [units]
    electrode_width:           float      = 0.15                  # [units]
    electrode_pause:           float      = 0.75                  # [units]
    electrode_amps:            list       = default([0.])         # [V] TODO: what is this and units?
    dbs_action_bounds:         list       = default([-5, 5])      # [V]

    # Phase response curve parameters (Unchanged)
    electrode_prc_scaling:     float      = 1.0
    electrode_prc_type:        str        = 'dummy'
    naive_dbs:                 bool       = False

    # Stimulation parameters (Unchanged)
    verbose_dt:                float      = 0.05                  # [cs] (=0.0005 seconds)
    total_episode_len:         int        = 5_000                 # [cs] (=50 seconds)
    reward_func:               str | None = None                  # setup in get_env_*_params
    observe_wind_counts:       int        = 130                   # [counts], how many periods we show to RL agent in sliding window

    init_state_type:           str        = 'normal'
    init_state_mean:           float      = np.pi                 # [Hz]
    init_state_sd:             float      = 0.6                   # [Hz]

    # Temporal features parameters TODO: test if only relevant for env1 and env2
    temporal_drift:            bool       = False
    random_freq_update:        bool       = True
    save_events:               bool       = False                 # to save times of temporal drift
    electrode_drift_freq:      int        = 7
    plasticity_drift_freq:     int        = 1
    plasticity_percent:        float      = 2                     # [%]
    reset_plasticity_episode:  int        = 7

    encapsulation_drift_freq:  int        = 5
    encapsulation_percent:     float      = 2                     # [%]
    mov_modulation_drift_freq: int        = 0

    # Spatial features parameters   TODO: test which envs are relevant
    spatial_feature:           bool       = False
    spatial_var_freq:          int        = -1                    # for train, how freq-ly we vary electrode coordinates and RAND_SEED

    # Generated by generate_w0_with_locus in get_env_*_params
    w0_without_locus:          Any        = None
    locus_without_w0:          Any        = None
    locus_mask:                Any        = None


def _with_generated_locus(cfg: EnvConfig, **overrides) -> EnvConfig:
    """
    Returns a copy of cfg with w0, neuron grid and locus generated, plus any overrides.
    Uses the global numpy random state.
    """
    (w0,
    neur_coords, neur_grid,
    w0_no_locus, locus_no_w0, mask) = generate_w0_with_locus(
        n_neurons=cfg.num_oscillators,
        grid_size=cfg.grid_size,
        coord_modif=cfg.coord_modif,
        locus_center=cfg.locus_center,
        locus_size=cfg.locus_size,
        wmuL=cfg.wmuL,
        wsdL=cfg.wsdL,
        show=False, vertical_layer=4)

    return replace(cfg,
                   w0=w0,
                   neur_coords=neur_coords,
                   neur_grid=neur_grid,
                   w0_without_locus=w0_no_locus,
                   locus_without_w0=locus_no_w0,
                   locus_mask=mask,
                   **overrides)


def get_env_train_params(env_type='env0', seed=0, reward_func='bbpow_action'):
    """
    Returns the parameters for the given environment type and seed.
    Make sure to set numpy random seed before calling this function.
    Args:
        env_type (str): The environment type.
        seed (int): The random seed.
        reward_func (str): The reward function.
    Returns:
        EnvConfig: The parameters for the given environment type and seed.
    """
    return _with_generated_locus(EnvConfig(),
                                 rand_seed=seed,
                                 reward_func=reward_func)


def get_env_eval_params(n_envs=2, env_seeds=(11, 10, 20, 30, 40), env_type='env0', reward_func='bbpow_action'):
    """
    Returns a list of the parameters for the eval environments.
    Make sure to set numpy random seed before calling this function.
    Args:
        n_envs (int): The number of environments to generate.
        env_seeds (sequence): The random seeds for the environments.
        env_type (str): The environment type.
        reward_func (str): The reward function.
    Returns:
        list[EnvConfig]: the parameters for the different eval environments.
    """
    if len(env_seeds) < n_envs:
        raise ValueError('Not enough env_seeds provided.')

    return [_with_generated_locus(EnvConfig(),
                                  rand_seed=env_seeds[i],     # different from train params
                                  total_episode_len=1000,     # different from train params
                                  reward_func=reward_func)
            for i in range(n_envs)]
