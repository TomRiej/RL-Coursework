from collections import deque
import numpy as np
import gymnasium as gym
from scipy.signal import butter, sosfilt

from environment.utils import units2sec



class BetaEnvelopeWrapper(gym.Wrapper):
    """
    Wraps a gym environment to add a beta envelope filter to the observations.
    Uses a causal filter.
    """
    def __init__(self, env, cfg, band=(12.5, 21), bp_order=1,
                 lp_cutoff=5.0, lp_order=1, n_lags=13, lag_spacing=10, eps=1e-12):
        super().__init__(env)
        self.cfg = cfg

        # init filters
        fs = 1 / units2sec(cfg.verbose_dt)
        self.bp = butter(bp_order, band, btype="band", fs=fs, output="sos")
        self.lp = butter(lp_order, lp_cutoff, btype="lowpass", fs=fs, output="sos")

        # setup envelope sampling points (lags)
        self.n_lags = n_lags
        self.lag_spacing = lag_spacing
        self.eps = eps
        self.history = deque(maxlen=(n_lags - 1) * lag_spacing + 1)

        # new observation space
        self.observation_space = gym.spaces.Box(low=np.log10(eps),
                                                high=np.inf,
                                                shape=(n_lags,),
                                                dtype=np.float32)
        # init filter state
        self._zero_filters()

    def _zero_filters(self):
        self.zi_bp = np.zeros((self.bp.shape[0], 2))
        self.zi_lp = np.zeros((self.lp.shape[0], 2))

    def _warmup_filters(self):
        y, self.zi_bp = sosfilt(self.bp, self.env.theta_record_transient, zi=self.zi_bp)
        envelope, self.zi_lp = sosfilt(self.lp, y**2, zi=self.zi_lp)
        for i in range(-1, -len(envelope)-1, -1):
            self.history.append(np.log10(max(envelope[i], self.eps)))

        # chunk_size = int((self.cfg.electrode_width + self.cfg.electrode_pause) / self.cfg.verbose_dt)
        # for i in range(0, len(self.env.theta_record_transient)-chunk_size, chunk_size):
        #     chunk = self.env.theta_record_transient[i:i+chunk_size]
        #     self.history.append(self._filter(chunk))

    def _filter(self, new_samples):
        # TODO: band-pass (zi=self.zi_bp) -> square -> low-pass (zi=self.zi_lp)
        y, self.zi_bp = sosfilt(self.bp, new_samples, zi=self.zi_bp)
        envelope, self.zi_lp = sosfilt(self.lp, y**2, zi=self.zi_lp)

        # TODO: return log10(max(last value, eps))
        return np.log10(max(envelope[-1], self.eps))

    def _obs(self):
        # TODO: every lag_spacing-th value of history, newest first, float32
        h = list(self.history)
        return np.array(h[-1::-self.lag_spacing], dtype=np.float32)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        self._zero_filters()
        self._warmup_filters()
        # TODO: zero filter states; warm up on env.unwrapped.theta_record_transient
        # TODO: fill history so the first obs has all n_lags values
        return self._obs(), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        new = None  # TODO: env.unwrapped.theta_records (17-19 new samples, not the window)
        self.history.append(self._filter(new))
        return self._obs(), reward, terminated, truncated, info


if __name__ == "__main__":
    from Reproduction.src.train_model import make_train_env

    seed = 0
    env, env_cfg = make_train_env(seed)
    env = BetaEnvelopeWrapper(env, env_cfg)
    env.reset()
