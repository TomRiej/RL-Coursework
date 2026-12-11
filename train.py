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
from Utils.agent_plotter import RivestPlotter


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

def make_train_env(seed, reward_fn="my_bbpow_th") -> tuple[SpatialKuramoto, EnvConfig]:
    """
    Creates a DBS-Gym environment for training for the given seed.
    Args:
        seed (int): Random seed for environment.
    Returns:
        env (SpatialKuramoto): DBS-Gym environment.
        env_cfg (EnvConfig): Environment parameters.
    """
    np.random.seed(seed)
    env_cfg = get_env_train_params(seed=seed, reward_func=reward_fn)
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
    w = 24  # label column width
    logger.info("=="*30)
    logger.info("Env params/")
    logger.info(f"\t{'Environment type:':<{w}}TODO")
    logger.info(f"\t{'Environment seed:':<{w}}{env_cfg.rand_seed}")
    logger.info(f"\t{'Steps per episode:':<{w}}{env_cfg.total_episode_len}")
    logger.info(f"\t{'Action range:':<{w}}{env_cfg.dbs_action_bounds}")
    logger.info(f"\t{'Temporal drift:':<{w}}{env_cfg.temporal_drift}")
    logger.info(f"\t{'Spatial features:':<{w}}{env_cfg.spatial_feature}")
    logger.info(f"\t{'Reward function:':<{w}}{env_cfg.reward_func}")
    if rl_cfg.encoder == "beta_envelope":
        logger.info(f"\t{'Encoder:':<{w}}{rl_cfg.encoder}")
    else:
        logger.info(f"\t{'Encoder:':<{w}}{rl_cfg.encoder}: Unknown (defaulting to none)")
    logger.info("Model params/")
    logger.info(f"\t{'Model name:':<{w}}{model_name}")
    logger.info(f"\t{'Num params:':<{w}}TODO")
    logger.info(f"\t{'Total timesteps:':<{w}}{rl_cfg.total_timesteps}")
    if model_name.lower() == "rivest":
        for name in rl_cfg.RIVEST_PARAMS:
            logger.info(f"\t{name + ':':<{w}}{getattr(rl_cfg, name)}")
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
    env, env_cfg = make_train_env(rl_cfg.seed,                  # RL seed is leading -> sets Env seed
                                  reward_fn=rl_cfg.reward_fn)   # reward function from config
    if rl_cfg.encoder == "beta_envelope":
        from Utils.encoders import BetaEnvelopeEncoder
        env = BetaEnvelopeEncoder(env, env_cfg)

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
        logger.error("!!!!! Training interrupted by user. !!!!!")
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

    # Plot the training progress
    plotter = RivestPlotter(rl_cfg.tb_dir + file_name + ".csv")
    plotter.training_curves()




if __name__ == "__main__":
    main()
