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
        """Resets the filter states to zero."""
        self.zi_bp = np.zeros((self.bp.shape[0], 2))
        self.zi_lp = np.zeros((self.lp.shape[0], 2))

    def _warmup_and_fill_history(self):
        """Gets the filters close to steady state response: the transients have already passed during the
        environment reset. This gives the agent the most accurate envelope for coming steps.
        We mimick the way the filter would work in real time: new chunks extend the filter,
        as to have the same time betweeen samples.
        We fill the history buffer with the warmup chunks."""
        # Chunk size is variable: 17-19 samples, but its negligible for warming up the filters.
        chunk_size = int((self.cfg.electrode_width + self.cfg.electrode_pause) / self.cfg.verbose_dt)
        i = 0
        while i + chunk_size < len(self.env.theta_record_transient):
            chunk = self.env.theta_record_transient[i:i+chunk_size]
            self.history.append(self._filter(chunk))
            i += chunk_size

    def _filter(self, new_samples):
        """Applie the filters on the new samples to return the envelope.
        1) band-pass filter: Keep only the band of interest (12.5-21 Hz)
        2) Rectification: two choices: y**2 or |y|. Square chosen. In the end doesn't matter as we take the log: factor 2 left over.
        3) low-pass filter: removes 2f ripple caused by squaring, and additional harmonics if |y| is used.
        4) return log10 of last envelope value floored to eps

        Args:
            new_samples (np.ndarray): The new samples to filter.
        Returns:
            float: The log10 of the maximum envelope value, or eps if zero."""
        y, self.zi_bp = sosfilt(self.bp, new_samples, zi=self.zi_bp)
        envelope, self.zi_lp = sosfilt(self.lp, y**2, zi=self.zi_lp)

        return np.log10(max(envelope[-1], self.eps))

    def _obs(self):
        """Returns the current observation, which is the log10 of the envelope values,
        every lag_spacing-th value of history, newest first, float32."""
        h = list(self.history)
        return np.array(h[-1::-self.lag_spacing], dtype=np.float32)

    def reset(self, **kwargs):
        """Resets the environment and filters, warms up the filters to remove transients,
        then returns the initial observation and info."""
        _, info = self.env.reset(**kwargs)
        self._zero_filters()
        self._warmup_and_fill_history()
        return self._obs(), info

    def step(self, action):
        """Steps the environment, filters the new samples, and returns the observation, reward, and done flags."""
        _, reward, terminated, truncated, info = self.env.step(action)
        new = self.env.theta_records
        self.history.append(self._filter(new))
        return self._obs(), reward, terminated, truncated, info


if __name__ == "__main__":
    from Reproduction.src.train_model import make_train_env

    seed = 0
    env, env_cfg = make_train_env(seed)
    env = BetaEnvelopeWrapper(env, env_cfg)
    s, info = env.reset()
    print(s)
    s2, _, _, _, _ = env.step([1])
    print(s2)
