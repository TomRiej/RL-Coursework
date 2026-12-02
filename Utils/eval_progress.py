"""
Progress bar for the paper's evaluation loop (aDBS_RL.evaluate_HF_DBS).

Import:  from Utils.eval_progress import ProgressModel
"""
import warnings

from tqdm import TqdmExperimentalWarning
from tqdm.rich import tqdm

warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)


class ProgressModel:
    """
    Wraps a model so every predict() call (= one env step in the paper's
    evaluate_policy_) advances a progress bar. Passes predict() through
    unchanged, so evaluation results are unaffected.
    """
    def __init__(self, model, envs, episodes_per_env):
        self.model = model
        self.n_envs = len(envs)
        self.steps_per_env = envs[0].total_episode_counts * episodes_per_env
        self.steps = 0
        self.pbar = tqdm(total=self.steps_per_env * self.n_envs, desc=f"Env 1/{self.n_envs}")

    def predict(self, *args, **kwargs):
        self.steps += 1
        self.pbar.update(1)
        if self.steps % self.steps_per_env == 0 and self.steps < self.pbar.total:
            self.pbar.set_description(f"Env {self.steps // self.steps_per_env + 1}/{self.n_envs}")
        return self.model.predict(*args, **kwargs)

    def close(self):
        self.pbar.close()
