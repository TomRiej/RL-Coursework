import os
os.environ["JAX_PLATFORMS"] = "cpu"

from environment.env import SpatialKuramoto
from environment.env_configs.env0 import (params_dict_train, n_neurons,
                                          grid_size, coord_modif)
from environment.utils import generate_w0_with_locus
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

import numpy as np
import time
import logging

SEED = 0


logging.basicConfig(
    level=logging.INFO,
    format='[%(filename)s] %(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler("Recreation/logs/timings.log"),
        logging.StreamHandler()])


def setup_env(seed):
    np.random.seed(seed)  # generate_w0_with_locus uses the global numpy RNG when env is setup
    """
    Set up the environment with the given parameters and generate w0 with locus.
    Taken from DBS-Gym / train_aDSB_with_RL.ipynb with modifications to seed properly
    """
    # Natural frequencies of neurons: background w0 plus a beta-oscillation locus
    (w0, ncoords, ngrid,
     w0_without_locus, locus_without_w0, locus_mask) = generate_w0_with_locus(
                n_neurons, grid_size, coord_modif,
                locus_center=params_dict_train["locus_center"],
                locus_size=params_dict_train["locus_size"],
                wmuL=params_dict_train["wmuL"],
                wsdL=params_dict_train["wsdL"],
                show=False, vertical_layer=4)

    params_dict_train["w0"] = w0
    params_dict_train["w0_without_locus"] = w0_without_locus
    params_dict_train["locus_without_w0"] = locus_without_w0
    params_dict_train["locus_mask"] = locus_mask
    params_dict_train["neur_coords"] = ncoords
    params_dict_train["neur_grid"] = ngrid
    params_dict_train["reward_func"] = "bbpow_action"
    params_dict_train["rand_seed"] = seed
    env = SpatialKuramoto(params_dict=params_dict_train)
    check_env(env)
    return env


if __name__ == "__main__":
    # print("Setting up logs")
    # setup_logs()
    print("Setting up environment...")
    env = setup_env(SEED)
    # agent = PPO("MlpPolicy", env, verbose=1, seed=SEED)
    print("Start timer and run 10000 steps...")
    start_time = time.time()
    for i in range(10000):
        env.step(env.action_space.sample())
    # agent.learn(total_timesteps=10000)
    end_time = time.time()
    logging.info(f"Training time: {end_time - start_time} seconds")
