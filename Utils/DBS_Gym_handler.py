import os
import numpy as np
import logging
logger = logging.getLogger(__name__)
os.environ["JAX_PLATFORMS"] = "cpu"

from environment.env import SpatialKuramoto
from environment.env_configs.env0 import params_dict_train, n_neurons, grid_size, coord_modif
from environment.utils import generate_w0_with_locus
from stable_baselines3.common.env_checker import check_env


def setup_params(seed):
    w0, ncoords, ngrid, w0_without_locus, locus_without_w0, locus_mask = generate_w0_with_locus(
                n_neurons, grid_size, coord_modif,
                locus_center=params_dict_train["locus_center"],
                locus_size=params_dict_train["locus_size"],
                wmuL=params_dict_train["wmuL"],
                wsdL=params_dict_train["wsdL"],
                show=False, vertical_layer=4)

    params_dict_train["w0"] = w0
    params_dict_train["neur_coords"] = ncoords
    params_dict_train["neur_grid"] = ngrid
    params_dict_train["locus_without_w0"] = locus_without_w0
    params_dict_train["w0_without_locus"] = w0_without_locus
    params_dict_train["locus_mask"] = locus_mask
    params_dict_train["rand_seed"] = seed
    params_dict_train["reward_func"] = "bbpow_action"

def get_params_dict(env='env0'):
    if env == 'env0':
        return params_dict_train
    else:
        raise ValueError(f"Unknown env: {env}")



def create_DBS_env(env='env0', seed=0, test=False):
    np.random.seed(seed)
    # TODO: add env selection logic

    logger.info(f"Creating {env} with seed {seed}...")
    setup_params(seed)
    env = SpatialKuramoto(params_dict_train)

    if test:
        logger.info("Checking env...")
        check_env(env)

    return env
