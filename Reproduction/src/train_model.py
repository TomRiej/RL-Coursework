# import argparse
import time
import logging
import numpy as np

# Original paper imports
from environment.env import SpatialKuramoto

# My imports
from Reproduction.configs.env_config import get_env_train_params
from Reproduction.configs.rl_config import get_rl_params
from stable_baselines3 import SAC

logger = logging.getLogger(__name__)

def make_train_env(seed):
    np.random.seed(seed)
    params = get_env_train_params(seed=seed)
    env = SpatialKuramoto(params)
    return env, params

def setup_logging(log_dir):
    logging.basicConfig(filename=log_dir + "train_env0_" + time.strftime("%Y%m%d-%H%M%S") + ".log",
                        level=logging.INFO,
                        format="%(levelname)s %(message)s")

def main():
    rl_params = get_rl_params()
    seed = rl_params['rand_seed']

    print("Generating training environment...")
    env, env_params = make_train_env(seed) # RL params seed is leading -> sets Env seed

    setup_logging(rl_params['log_dir'])

    # SAC model with all SB3 defaults
    model = SAC(
        "MlpPolicy",
        env,
        seed=seed,
        # device="cpu",
        verbose=1,
        tensorboard_log=rl_params['tb_dir']
    )

    logger.info("=="*30)
    logger.info("Env params/")
    logger.info("\tEnvironment type:\t\t" + "TODO")
    logger.info("\tEnvironment seed:\t\t" + str(seed))
    logger.info("\tSteps per episode:\t\t" + str(env_params['total_episode_len']))
    logger.info("\tAction range:\t\t\t" + str(env_params['dbs_action_bounds']))
    logger.info("\tTemporal drift:\t\t\t" + str(env_params['temporal_drift']))
    logger.info("\tSpatial features:\t\t" + str(env_params['spatial_feature']))
    logger.info("\tReward function:\t\t" + str(env_params['reward_func']))
    logger.info("Model params/")
    logger.info("\tModel name:\t\t\t" + "SAC")
    logger.info("\tNum params:\t\t\t" + "TODO")
    logger.info("\tTotal timesteps:\t\t" + str(rl_params['total_timesteps']))
    logger.info("--"*30)

    # Train the model
    model.learn(total_timesteps=rl_params['total_timesteps'],
        tb_log_name="SAC_env0",
        progress_bar=True)

    # Save the model
    save_path = rl_params['model_dir'] + "SAC_env0" + time.strftime("%Y%m%d-%H%M%S")
    model.save(save_path)
    logger.info(f"Model saved to {save_path}.zip")




if __name__ == "__main__":
    main()
