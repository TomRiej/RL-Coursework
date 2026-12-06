import argparse
import logging
import time
from dataclasses import asdict
import numpy as np

# DBS-Gym (Original paper) imports
from environment.env import SpatialKuramoto
from aDBS_RL.evaluate_HF_DBS import HFDBS, evaluate_hf_dbs as evaluate_aDBS  # evaluate_hf_dbs is a naming incosistency from the paper, it works for all adbs

# My imports
from Configs.env_config import EnvConfig, get_env_eval_params
from Configs.rl_config import RLConfig
# from Utils.eval_progress import ProgressModel

logger = logging.getLogger(__name__)


def setup_logging(log_dir, cfg):
    logging.basicConfig(filename=log_dir + f"eval/{cfg[0]}_env0_{cfg[2]}_" + time.strftime("%Y%m%d-%H%M%S") + ".log",
                        level=logging.INFO,
                        format="%(levelname)s %(message)s")

def parse_args():
    """
    Parse command line arguments for training model.
    Possible arguments:
        path (str): path to model to evaluate.
    """
    # Read the command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, help="path to model to evaluate")
    return parser.parse_args()

def get_rl_config(args) -> RLConfig:
    """
    Returns the RL config, overridden by the
    command line arguments if provided.
    """
    return RLConfig()

def make_eval_envs(n, seed) -> tuple[list[SpatialKuramoto], list[EnvConfig]]:
    np.random.seed(seed)

    env_cfgs = get_env_eval_params(n)
    envs = [SpatialKuramoto(asdict(cfg)) for cfg in env_cfgs]
    return envs, env_cfgs

def load_model(path, rl_cfg):
    if path is None:
        raise ValueError("Model path is not provided")

    # My trainer has a certain naming convention for saved models
    # If the naming convention is not followed, we can't infer information
    inferred_cfg = path.split("/")[-1].split("_")
    if len(inferred_cfg) != 5:
        print("Inferred model parameters are not valid, guessing SAC")
        model_name = "sac"  # we guess it's SAC
        inferred_cfg = ["Unknown"] * 5
    else:
        model_name = inferred_cfg[0]

    if model_name.lower() == "hf-dbs":
        print("Loading baseline HF-DBS model...")
        return HFDBS(rl_cfg.hf_dbs_amplitude), inferred_cfg

    elif model_name.lower() == "sac":
        print("Loading SAC model...")
        from stable_baselines3 import SAC
        return SAC.load(path), inferred_cfg

    elif model_name.lower() == "rivest":
        print("Loading Rivest model...")
        from Contribution.src.Rivest2004.RivestAgent import RivestAgent
        return RivestAgent.load(path), inferred_cfg

    else:
        raise ValueError(f"Unknown model name: {model_name}")

def log_eval_setup(rl_cfg, env_cfg, path, cfg):
    logger.info("=="*30)
    logger.info("Environment type:\t\t" + "TODO")
    logger.info("N evaluation envs:\t\t" + str(rl_cfg.n_eval_envs))
    logger.info("Episodes per env:\t\t" + str(rl_cfg.episodes_per_env))
    logger.info("Steps per episode:\t\t" + str(env_cfg.total_episode_len))
    logger.info("Action range:\t\t\t" + str(env_cfg.dbs_action_bounds))
    logger.info("Temporal drift:\t\t" + str(env_cfg.temporal_drift))
    logger.info("Spatial features:\t\t" + str(env_cfg.spatial_feature))
    logger.info("--"*30)
    logger.info("Inferred model parameters from path:")
    logger.info(str(path))
    logger.info("Model name:\t\t\t" + str(cfg[0]))
    # logger.info("env type:\t" + str(cfg[1]))
    logger.info("Total training timesteps:\t" + str(cfg[2]))
    logger.info("--"*30)


def main():
    # Setup configs
    args = parse_args()
    rl_cfg = get_rl_config(args)

    # Initialize evaluation environments
    eval_envs, env_cfgs = make_eval_envs(
        rl_cfg.n_eval_envs,
        rl_cfg.paper_eval_seed)
    env_cfg = env_cfgs[0]

    # Load the model
    model, inferred_cfg = load_model(args.path, rl_cfg)

    # Setup logging and log starting info
    setup_logging(rl_cfg.log_dir, inferred_cfg)
    log_eval_setup(rl_cfg, env_cfg, args.path, inferred_cfg)

    # Evaluating the model
    start_time = time.time()
    bbpow_mean, bbpow_std, e_mean, e_std = evaluate_aDBS(
            model,
            eval_envs,
            rl_cfg.episodes_per_env)

    # THIS COMMENTED BLOCK IS EVALUATION WITH PROGRESS BAR FOR LONGER EVALUATIONS
    # progress_model = ProgressModel(model, eval_envs, rl_cfg.episodes_per_env)
    # try:
    #     bbpow_mean, bbpow_std, e_mean, e_std = evaluate_aDBS(
    #         progress_model,
    #         eval_envs,
    #         rl_cfg.episodes_per_env)
    # finally:
    #     progress_model.close()

    end_time = time.time()

    logger.info(f"Eval Time taken:\t\t\t{end_time - start_time:.2f} seconds")
    logger.info(f"Beta Band power mean:\t\t{bbpow_mean:.6f}")
    logger.info(f"Beta Band power std:\t\t{bbpow_std:.6f}")

    # Calculate true energy mean and std
    true_e_mean = e_mean * env_cfg.dbs_action_bounds[1] / rl_cfg.episodes_per_env
    true_e_std = e_std * env_cfg.dbs_action_bounds[1] / rl_cfg.episodes_per_env
    logger.info(f"Stimulation Energy mean:\t{true_e_mean:.2f}")
    logger.info(f"Stimulation Energy std:\t{true_e_std:.2f}")
    logger.info("--"*30)

    # Compare to DBS-off and HF-DBS baseline
    baseline_bbpow_mean = rl_cfg.dbs_off_bbpow_mean
    baseline_e_mean = rl_cfg.hf_dbs_energy_mean

    logger.info(f"\t\t\tBeta-band power (%)\t\tStimulation Energy (%)")
    logger.info(f"DBS-off\t100.0 ± 0.0\t\t\t\t0.0 ± 0.0")
    logger.info(f"HF-DBS\t\t19.27 ± 1.82\t\t\t\t100.0 ± 0.0")
    logger.info("Result\t\t"+
                f"{bbpow_mean/baseline_bbpow_mean*100:.2f} ± {bbpow_std/baseline_bbpow_mean*100:.2f}\t\t\t"+
                f"{true_e_mean/baseline_e_mean*100:.2f} ± {true_e_std/baseline_e_mean*100:.2f}")
    logger.info("=="*30)



if __name__ == '__main__':
    main()
