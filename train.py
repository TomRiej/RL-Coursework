import argparse
import logging
import time
import numpy as np
from dataclasses import asdict

# DBS-Gym (Original paper) imports
from environment.env import SpatialKuramoto

# My imports
from Configs.env_config import EnvConfig, get_env_train_params
from Configs.rl_config import RLConfig
from Utils.tb_dump import format_tb_tables


logger = logging.getLogger(__name__)


def setup_logging(path):
    logging.basicConfig(filename=path,
                        level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

def parse_args():
    """
    Parse command line arguments for training model.
    Possible arguments:
        model (str): Model to use for training (default: SAC).
        seed (int): Random seed for training (default set in rl_config).
        total_timesteps (int): Total timesteps for training (default set in rl_config).
    """
    # Read the command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="SAC", help="Model to use for training (default: SAC)")
    parser.add_argument("--seed", type=int, help="Random seed for training (default set in rl_config)")
    parser.add_argument("--total_timesteps", type=int, help="Total timesteps for training (default set in rl_config)")
    return parser.parse_args()

def get_rl_config(args) -> RLConfig:
    """
    Returns the RL config, with seed and total_timesteps overridden by the
    command line arguments if provided.
    """
    overrides = {"seed": args.seed, "total_timesteps": args.total_timesteps}
    return RLConfig(**{k: v for k, v in overrides.items() if v is not None})

def make_train_env(seed) -> tuple[SpatialKuramoto, EnvConfig]:
    """
    Creates a DBS-Gym environment for training for the given seed.
    Args:
        seed (int): Random seed for environment.
    Returns:
        env (SpatialKuramoto): DBS-Gym environment.
        env_cfg (EnvConfig): Environment parameters.
    """
    np.random.seed(seed)
    env_cfg = get_env_train_params(seed=seed)
    env = SpatialKuramoto(asdict(env_cfg))
    return env, env_cfg

def init_model(model_name, rl_cfg, env, device='cuda'):
    """
    Initializes the model based on the given model name and configuration.
    Args:
        model_name (str): Name of the model to initialize.
        rl_cfg (RLConfig): RL configuration.
        env (SpatialKuramoto): DBS-Gym environment.
        device (str): Device to use for training.
    Returns:
        model: Initialized model.
    """
    if model_name.lower() == "sac":
        # SAC model with all SB3 defaults
        from stable_baselines3 import SAC
        model = SAC(
            "MlpPolicy",
            env,
            seed=rl_cfg.seed,
            device=device,
            verbose=1,
            tensorboard_log=rl_cfg.tb_dir)

    elif model_name.lower() == "rivest":
        # Basic rivest model from Rivest et al. (2004)
        from Contribution.src.Rivest2004.RivestAgent import RivestAgent
        model = RivestAgent(env, rl_cfg,
                            seed=rl_cfg.seed,
                            tensorboard_log=rl_cfg.tb_dir)

    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model

def log_training_setup(rl_cfg, env_cfg, model_name):
    logger.info("=="*30)
    logger.info("Env params/")
    logger.info("\tEnvironment type:\t\t" + "TODO")
    logger.info("\tEnvironment seed:\t\t" + str(env_cfg.rand_seed))
    logger.info("\tSteps per episode:\t\t" + str(env_cfg.total_episode_len))
    logger.info("\tAction range:\t\t\t" + str(env_cfg.dbs_action_bounds))
    logger.info("\tTemporal drift:\t\t\t" + str(env_cfg.temporal_drift))
    logger.info("\tSpatial features:\t\t" + str(env_cfg.spatial_feature))
    logger.info("\tReward function:\t\t" + str(env_cfg.reward_func))
    logger.info("Model params/")
    logger.info("\tModel name:\t\t\t\t" + model_name)
    logger.info("\tNum params:\t\t\t\t" + "TODO")
    logger.info("\tTotal timesteps:\t\t" + str(rl_cfg.total_timesteps))
    logger.info("--"*30)

def log_training_progress(tb_dir):
    tables = format_tb_tables(tb_dir)
    logger.info(f"Training updates from {tb_dir} ({len(tables)} logged steps)")
    for table in tables:
        for line in table.splitlines():
            logger.info(line)
    logger.info("--"*30)


def main():
    # Setup configs
    args = parse_args()
    rl_cfg = get_rl_config(args)

    # Initialize environment
    env, env_cfg = make_train_env(rl_cfg.seed)  # RL seed is leading -> sets Env seed

    # Initialize the model
    model = init_model(args.model, rl_cfg, env)

    # Dynamic file name based on model, total timesteps, and seed
    file_name = f"{args.model}_env0_{rl_cfg.total_timesteps}_seed{rl_cfg.seed}_" + time.strftime("%Y%m%d-%H%M%S")

    # Setup logging and log starting information
    setup_logging(rl_cfg.log_dir + "train/" + file_name + ".log")
    log_training_setup(rl_cfg, env_cfg, args.model)

    # Train the model
    try:
        model.learn(total_timesteps=rl_cfg.total_timesteps,
            tb_log_name=file_name,
            progress_bar=True)
    except KeyboardInterrupt:
        logger.info("!!!!! Training interrupted by user. !!!!!")
        exit(0)
    except Exception as e:
        logger.error(f"!!!!! Training failed: {e} !!!!!")
        raise e


    # Save the model
    model.save(rl_cfg.model_dir + file_name)
    logger.info(f"Model saved to {rl_cfg.model_dir + file_name}.zip")

    # SAC uses a tensorboard, so we log training progress from this.
    if args.model.lower() == "sac":
        log_training_progress(model.logger.get_dir()) # sometimes model appends extra chars to prevent duplicates, get the actual dir




if __name__ == "__main__":
    main()
