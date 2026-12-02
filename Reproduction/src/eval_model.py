import argparse
import logging
import time
from dataclasses import asdict
import numpy as np

# Original paper imports
from environment.env import SpatialKuramoto
from aDBS_RL.evaluate_HF_DBS import HFDBS, evaluate_hf_dbs

# My imports
from Reproduction.configs.env_config import EnvConfig, get_env_eval_params
from Reproduction.configs.rl_config import RLConfig

logger = logging.getLogger(__name__)


def make_eval_envs(n, seed) -> tuple[list[SpatialKuramoto], list[EnvConfig]]:
    np.random.seed(seed)

    env_cfgs = get_env_eval_params(n)
    envs = [SpatialKuramoto(asdict(cfg)) for cfg in env_cfgs]
    return envs, env_cfgs


def setup_logging(log_dir):
    logging.basicConfig(filename=log_dir + "eval_env0_" + time.strftime("%Y%m%d-%H%M%S") + ".log",
                        level=logging.INFO,
                        format="%(levelname)s %(message)s")


def parse_args():
    pass


def main():
    rl_cfg = RLConfig()

    print("Generating evaluation environments...")
    eval_envs, env_cfgs = make_eval_envs(
        rl_cfg.n_eval_envs,
        rl_cfg.paper_eval_seed)
    env_cfg = env_cfgs[0]

    setup_logging(rl_cfg.log_dir)

    logger.info("=="*30)
    logger.info("Environment type:\t\t" + "TODO")
    logger.info("N evaluation envs:\t\t" + str(rl_cfg.n_eval_envs))
    logger.info("Episodes per env:\t\t" + str(rl_cfg.episodes_per_env))
    logger.info("Steps per episode:\t\t" + str(env_cfg.total_episode_len))
    logger.info("Action range:\t\t\t" + str(env_cfg.dbs_action_bounds))
    logger.info("Temporal drift:\t\t" + str(env_cfg.temporal_drift))
    logger.info("Spatial features:\t\t" + str(env_cfg.spatial_feature))
    logger.info("--"*30)

    print("Loading baseline HF-DBS model...")
    baseline_model = HFDBS(rl_cfg.hf_dbs_amplitude)

    print("Evaluating baseline HF-DBS model...")
    start_time = time.time()
    bbpow_mean, bbpow_std, e_mean, e_std = evaluate_hf_dbs(
        baseline_model,
        eval_envs,
        rl_cfg.episodes_per_env)
    end_time = time.time()

    logger.info(f"Time taken:\t\t\t\t{end_time - start_time:.2f} seconds")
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
    logger.info(f"HF-DBS\t\t20.0 ± TODO\t\t\t\t100.0 ± 0.0")
    logger.info("Result\t\t"+
                f"{bbpow_mean/baseline_bbpow_mean*100:.2f} ± {bbpow_std/baseline_bbpow_mean*100:.2f}\t\t\t"+
                f"{true_e_mean/baseline_e_mean*100:.2f} ± {true_e_std/baseline_e_mean*100:.2f}")
    logger.info("=="*30)



if __name__ == '__main__':
    main()
