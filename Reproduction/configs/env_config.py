import numpy as np
from copy import deepcopy

from environment.utils import generate_w0_with_locus

train_params = {
    # Setup parameters
    'rand_seed':            None,           # setup in get_params
    'verbose':              1,              # what is 1 what is 0?

    # Environment parameters (Unchanged)
    'model_type':           '2dspatial',
    'K':                    0.52,           # TODO: what is this?
    'num_oscillators':      512,            # number of oscillators in Kuramoto model
    'grid_size':            [8,8,8],        # grid size for 2dspatial model

    'w0':                   None,           # [rad/sec] TODO: check this unit?
    'wmuL':                 17,             # [Hz]
    'wsdL':                 1,              # [Hz]
    'neur_coords':          None,           # Setup in get_params
    'neur_grid':            None,           # Setup in get_params
    'coord_modif':          0.1,            # TODO: what is this?
    'spatial_kernel':       'cos',          # cosine kernel for spatial degradation
    'wavelet_amp':          1.0,            # [mV] TODO: check unit?
    'wavelet_steepness':    0.6,            # [] TODO: check unit?

    # aDBS (RL agent) parameters (Unchanged)
    'elec_coords':          [[4, 3, 4]],    # stimulation contact coordinates
    'rec_coords':           [[1, 1, 1]],    # recording contact coordinates
    'directed_stimulation': False,
    'conduct_modifier':     0.1,            # the bigger, the less is kernel TODO: what is this?
    'recording_kernel':     'naive',        # TODO: what is this?
    'locus_size':           0.55,           # TODO: which unit?
    'locus_center':         [4, 4, 4],      # beta locus centre coordinates

    # The paper calls these IRL parameters (Unchanged)
    'transient_state_len':  200.,           # [units]
    'electrode_width':      0.15,           # [units]
    'electrode_pause':      0.75,           # [units]
    'electrode_amps':       [0.],           # [V] TODO: what is this and units?
    'dbs_action_bounds':    [-5, 5],        # [V]

    # Phase response curve parameters (Unchanged)
    'electrode_prc_scaling': 1.0,           #
    'electrode_prc_type':   'dummy',        #
    'naive_dbs':            False,

    # Stimulation parameters (Unchanged)
    'verbose_dt':           0.05,           # [cs] (=0.0005 seconds)
    'total_episode_len':    5_000,           # [cs] (=50 seconds)
    'reward_func':          None,           # setup in get_params
    'observe_wind_counts':  130,            # [counts], how many periods we show to RL agent in sliding window

    'init_state_type':      'normal',
    'init_state_mean':      np.pi,          # [Hz]
    'init_state_sd':        0.6,            # [Hz]

    # Temporal features parameters TODO: test if only relevant for env1 and env2
    'temporal_drift':       False,
    'random_freq_update':   True,
    'save_events':          False,          # to save times of temporal drift
    'electrode_drift_freq':     0,
    'plasticity_drift_freq':    0,
    'plasticity_percent':       0,          # [%]
    'reset_plasticity_episode': 0,

    'encapsulation_drift_freq': 0,
    'encapsulation_percent':    0,          # [%]
    'mov_modulation_drift_freq': 0,

    # Spatial features parameters   TODO: test which envs are relevant
    'spatial_feature':      False,
    'spatial_var_freq':     -1,             # for train, how freq-ly we vary electrode coordinates  and RAND_SEED
}


def get_env_train_params(env_type='env0', seed=0, reward_func='bbpow_action'):
    """
    Returns the parameters for the given environment type and seed.
    Make sure to set numpy random seed before calling this function.
    Args:
        env_type (str): The environment type.
        seed (int): The random seed.
        reward_func (str): The reward function.
    Returns:
        dict: The parameters for the given environment type and seed.
    """
    params = deepcopy(train_params)
    (w0,
    neur_coords, neur_grid,
    w0_no_locus, locus_no_w0, mask) = generate_w0_with_locus(
        n_neurons=params['num_oscillators'],
        grid_size=params['grid_size'],
        coord_modif=params['coord_modif'],
        locus_center=params['locus_center'],
        locus_size=params['locus_size'],
        wmuL=params['wmuL'],
        wsdL=params['wsdL'],
        show=False, vertical_layer=4)

    params['w0'] = w0
    params['neur_coords'] = neur_coords
    params['neur_grid'] = neur_grid
    params['w0_without_locus'] = w0_no_locus
    params['locus_without_w0'] = locus_no_w0
    params['locus_mask'] = mask
    params['rand_seed'] = seed
    params['reward_func'] = reward_func

    return params

def get_env_eval_params(n_envs=2, env_seeds=[11, 10, 20, 30, 40], env_type='env0', reward_func='bbpow_action'):
    """
    Returns a list of the parameters for the eval environments.
    Make sure to set numpy random seed before calling this function.
    Args:
        n_envs (int): The number of environments to generate.
        env_seeds (list): The random seeds for the environments.
        env_type (str): The environment type.
        reward_func (str): The reward function.
    Returns:
        list: list of the parameters for the different eval environments.
    """
    if len(env_seeds) < n_envs:
        raise ValueError('Not enough env_seeds provided.')

    params_list = []
    for i in range(n_envs):
        params = deepcopy(train_params)
        (w0,
        neur_coords, neur_grid,
        w0_no_locus, locus_no_w0, mask) = generate_w0_with_locus(
            n_neurons=params['num_oscillators'],
            grid_size=params['grid_size'],
            coord_modif=params['coord_modif'],
            locus_center=params['locus_center'],
            locus_size=params['locus_size'],
            wmuL=params['wmuL'],
            wsdL=params['wsdL'],
            show=False, vertical_layer=4)

        params['w0'] = w0
        params['neur_coords'] = neur_coords
        params['neur_grid'] = neur_grid
        params['w0_without_locus'] = w0_no_locus
        params['locus_without_w0'] = locus_no_w0
        params['locus_mask'] = mask
        params['rand_seed'] = env_seeds[i]      # different from train_params
        params['total_episode_len'] = 1000      # different from train_params
        params['reward_func'] = reward_func
        params_list.append(params)

    return params_list
