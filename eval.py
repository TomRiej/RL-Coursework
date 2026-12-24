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
from Utils.agent_plotter import RivestPlotter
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
    parser.add_argument("--model", type=str, help="'hf-dbs' for hf-dbs with rl_cfg amplitude")
    parser.add_argument("--n_eval_envs", type=int, help="number of evaluation environments")
    return parser.parse_args()


def make_eval_envs(n, seed, encoder="") -> tuple[list[SpatialKuramoto], list[EnvConfig]]:
    np.random.seed(seed)

    env_cfgs = get_env_eval_params(n)
    envs = [SpatialKuramoto(asdict(cfg)) for cfg in env_cfgs]
    if encoder == "beta_envelope":
        print("Applying beta envelope encoder...")

        from Utils.encoders import BetaEnvelopeEncoder
        envs = [BetaEnvelopeEncoder(env, cfg) for env, cfg in zip(envs, env_cfgs)]
    return envs, env_cfgs

def load_model(path, model, rl_cfg):
    if path is None:
        model_name = model
        inferred_cfg = ["Unknown"] * 5
        print(f"using model name: {model_name}")
    else:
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

    elif model_name.lower() == "threshold":
        print("Loading threshold model...")
        from Utils.threshold_model import ThresholdModel
        return ThresholdModel(path), inferred_cfg

    else:
        raise ValueError(f"Unknown model name: {model_name}")

def log_eval_setup(rl_cfg, env_cfg, path, cfg):
    w = 24
    logger.info("=="*30)
    logger.info(f"{'Environment type:':<{w}}TODO")
    logger.info(f"{'N evaluation envs:':<{w}}{rl_cfg.n_eval_envs}")
    logger.info(f"{'Episodes per env:':<{w}}{rl_cfg.episodes_per_env}")
    logger.info(f"{'Steps per episode:':<{w}}{env_cfg.total_episode_len}")
    logger.info(f"{'Action range:':<{w}}{env_cfg.dbs_action_bounds}")
    logger.info(f"{'Temporal drift:':<{w}}{env_cfg.temporal_drift}")
    logger.info(f"{'Spatial features:':<{w}}{env_cfg.spatial_feature}")
    logger.info("--"*30)
    logger.info("Inferred model parameters from path:")
    logger.info(str(path))
    logger.info(f"{'Model name:':<{w}}{str(cfg[0])}")
    # logger.info("env type:\t" + str(cfg[1]))
    logger.info(f"{'Total training timesteps:':<{w}}{str(cfg[2])}")
    logger.info("--"*30)

def log_eval_results(env_cfg, rl_cfg,
                    start_time, end_time,
                    bbpow_mean, bbpow_std,
                    e_mean, e_std):
    w=24
    logger.info(f"{'Eval Time taken:':<{w}}{end_time - start_time:.2f} seconds")
    logger.info(f"{'Beta Band power mean:':<{w}}{bbpow_mean:.6f}")
    logger.info(f"{'Beta Band power std:':<{w}}{bbpow_std:.6f}")

    # Calculate true energy mean and std
    true_e_mean = e_mean * env_cfg.dbs_action_bounds[1] / rl_cfg.episodes_per_env
    true_e_std = e_std * env_cfg.dbs_action_bounds[1] / rl_cfg.episodes_per_env
    logger.info(f"{'Stimulation Energy mean:':<{w}}{true_e_mean:.2f}")
    logger.info(f"{'Stimulation Energy std:':<{w}}{true_e_std:.2f}")
    logger.info("--"*30)

    # Compare to DBS-off and HF-DBS baseline
    baseline_bbpow_mean = rl_cfg.dbs_off_bbpow_mean
    baseline_e_mean = rl_cfg.hf_dbs_energy_mean

    w=22
    logger.info(f"{'':<{16}}{'Beta-band power (%)':<{w}}{'Stimulation Energy (%)':<{w}}")
    logger.info(f"{'DBS-off':<{16}}{'100.0 ± 0.0':<{w}}{'0.0 ± 0.0':<{w}}")
    logger.info(f"{'HF-DBS':<{16}}{'19.27 ± 1.82':<{w}}{'100.0 ± 0.0':<{w}}")
    logger.info(f"{'Result':<{16}}"+
                f"{f'{bbpow_mean/baseline_bbpow_mean*100:.2f} ± {bbpow_std/baseline_bbpow_mean*100:.2f}':<{w}}"+
                f"{f'{true_e_mean/baseline_e_mean*100:.2f} ± {true_e_std/baseline_e_mean*100:.2f}':<{w}}")
    logger.info("=="*30)

def main():
    # Setup configs
    args = parse_args()
    if args.n_eval_envs is not None:
        rl_cfg = RLConfig(n_eval_envs=args.n_eval_envs)
    else:
        rl_cfg = RLConfig()


    # Load the model
    model, inferred_cfg = load_model(args.path, args.model, rl_cfg)

    # Initialize evaluation environments
    eval_envs, env_cfgs = make_eval_envs(
        rl_cfg.n_eval_envs,
        rl_cfg.paper_eval_seed,
        encoder=getattr(model, "cfg", rl_cfg).encoder)
    env_cfg = env_cfgs[0]


    # Setup logging and log starting info
    setup_logging(rl_cfg.log_dir, inferred_cfg)
    log_eval_setup(rl_cfg, env_cfg, args.path, inferred_cfg)

    # Evaluating the model
    try:
        if rl_cfg.recording:
            from Utils.recording_model import RecordingModel
            mdl = RecordingModel(model)
        else:
            mdl = model

        start_time = time.time()
        bbpow_mean, bbpow_std, e_mean, e_std = evaluate_aDBS(
            mdl,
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
    except KeyboardInterrupt:
        logger.error("!!!!! Evaluation interrupted by user !!!!!")
        exit(0)
    except Exception as e:
        logger.error(f"!!!!! Evaluation failed: {e} !!!!!")
        raise e

    log_eval_results(env_cfg, rl_cfg,
                     start_time, end_time,
                     bbpow_mean, bbpow_std,
                     e_mean, e_std)

    # print(f"{'Actions:':<{12}}" + "\t".join([f"{a*5}: {model.actions.count([a])}," for a in [0, -0.5]]))

    plotter = RivestPlotter(model=model)
    plotter.policy_curves()
    if rl_cfg.recording:
        plotter.policy_heatmap(observations=mdl.get_observations())
    else:
        plotter.policy_heatmap()




if __name__ == '__main__':
    main()
