import time
import logging
import numpy as np

# Original paper imports
from environment.env import SpatialKuramoto
from aDBS_RL.evaluate_HF_DBS import HFDBS, evaluate_hf_dbs

# My imports
from Reproduction.configs.env_config import get_env_eval_params
from Reproduction.configs.rl_config import get_rl_params

logger = logging.getLogger(__name__)

def make_eval_envs(n, seed):
    np.random.seed(seed)

    envs = []
    env_params = get_env_eval_params(n)
    for i in range(n):
        envs.append(SpatialKuramoto(env_params[i]))
    return envs

def setup_logging(log_dir):
    logging.basicConfig(filename=log_dir + "eval_env0_" + time.strftime("%Y%m%d-%H%M%S") + ".log",
                        level=logging.INFO,
                        format="%(levelname)s %(message)s")


def main():
    rl_params = get_rl_params()


    print("Generating evaluation environments...")
    eval_envs = make_eval_envs(
        rl_params['n_eval_envs'],
        rl_params['paper_eval_seed'])

    setup_logging(rl_params['log_dir'])

    logger.info("=="*30)
    logger.info("Environment type:\t\t" + "TODO")
    logger.info("N evaluation envs:\t\t" + str(rl_params['n_eval_envs']))
    logger.info("Episodes per env:\t\t" + str(rl_params['episodes_per_env']))
    logger.info("Steps per episode:\t\t" + str(eval_envs[0].params_dict['total_episode_len']))
    logger.info("Action range:\t\t\t" + str(eval_envs[0].params_dict['dbs_action_bounds']))
    logger.info("Temporal drift:\t\t" + str(eval_envs[0].params_dict['temporal_drift']))
    logger.info("Spatial features:\t\t" + str(eval_envs[0].params_dict['spatial_feature']))
    logger.info("--"*30)

    print("Loading baseline HF-DBS model...")
    baseline_model = HFDBS(rl_params['HF-DBS_amplitude'])

    print("Evaluating baseline HF-DBS model...")
    start_time = time.time()
    bbpow_mean, bbpow_std, e_mean, e_std = evaluate_hf_dbs(
        baseline_model,
        eval_envs,
        rl_params['episodes_per_env'])
    end_time = time.time()

    logger.info(f"Time taken:\t\t\t\t{end_time - start_time:.2f} seconds")
    logger.info(f"Beta Band power mean:\t\t{bbpow_mean:.6f}")
    logger.info(f"Beta Band power std:\t\t{bbpow_std:.6f}")

    # Calculate true energy mean and std
    true_e_mean = e_mean * eval_envs[0].params_dict['dbs_action_bounds'][1] / rl_params['episodes_per_env']
    true_e_std = e_std * eval_envs[0].params_dict['dbs_action_bounds'][1] / rl_params['episodes_per_env']
    logger.info(f"Stimulation Energy mean:\t{true_e_mean:.2f}")
    logger.info(f"Stimulation Energy std:\t{true_e_std:.2f}")
    logger.info("--"*30)

    # Compare to DBS-off and HF-DBS baseline
    baseline_bbpow_mean = rl_params["DBS-OFF_Beta_band_power_mean"]
    baseline_e_mean = rl_params["HF-DBS_Stimulation_Energy_mean"]


    logger.info(f"\t\t\tBeta-band power (%)\t\tStimulation Energy (%)")
    logger.info(f"DBS-off\t100.0 ± 0.0\t\t\t\t0.0 ± 0.0")
    logger.info(f"HF-DBS\t\t20.0 ± TODO\t\t\t\t100.0 ± 0.0")
    logger.info("Result\t\t"+
                f"{bbpow_mean/baseline_bbpow_mean*100:.2f} ± {bbpow_std/baseline_bbpow_mean*100:.2f}\t\t\t"+
                f"{true_e_mean/baseline_e_mean*100:.2f} ± {true_e_std/baseline_e_mean*100:.2f}")
    logger.info("=="*30)



if __name__ == '__main__':
    main()
