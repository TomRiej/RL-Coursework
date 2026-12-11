from collections import deque
import numpy as np
import gymnasium as gym
from scipy.signal import butter, sosfilt

from environment.utils import units2sec



class BetaEnvelopeEncoder(gym.Wrapper):
    """Replace DBS-Gym's raw LFP window with a short history of the causal
        log beta-power envelope. Used identically for SAC and the Rivest agent.

        Why: the raw window (2,340 samples) is odd in the signal (x and -x look
        different), but beta power is even, so a linear/sigmoid agent cannot read
        beta level from it directly. The envelope removes sign and phase, and
        shrinks the input from 2,340 to n_lags values (fewer MACs per decision).

        Pipeline, per env step (~18 new LFP samples, ~9 ms at fs = 2 kHz):
            1. Band-pass (Butterworth, `band`, default 12.5-21 Hz = the reward's
               low-beta band) keeps only beta.
            2. Square (y**2) turns the oscillation into power: a slow envelope
               plus a ripple at twice the beta frequency.
            3. Low-pass (`lp_cutoff`, default 5 Hz) removes that ripple.
            4. log10 of the last output (floored at `eps`) is appended to a
               history buffer: one value per step.
        Both filters are causal (`sosfilt`) and keep their state (`zi`) between
        steps, so each value uses only past samples and has no window-edge
        error. The price is a fixed delay (~50-90 ms for the default settings).

        Observation: `n_lags` values taken every `lag_spacing` steps from the
        history, newest first (default 13 lags x 10 steps = the last ~1.05 s,
        close to the 1.17 s raw window the reward is computed on).

        Reset: the filters are zeroed, then run over the env's DBS-off transient
        in step-sized chunks. This settles the filters and fills the history,
        so the first observation is already complete.

        Assumes the wrapper sits directly on SpatialKuramoto (it reads
        `theta_record_transient` after reset and `theta_records` after step).
        """
    def __init__(self, env, cfg, band=(12.5, 21), bp_order=1,
                 lp_cutoff=5.0, lp_order=1, n_lags=13, lag_spacing=10, eps=1e-12):
        super().__init__(env)
        self.cfg = cfg
        self.envelope_mean = -2.648298424561334
        self.envelope_std = 0.3602809399956055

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

    def _normalise(self, x):
        return (x - self.envelope_mean) / self.envelope_std

    def _obs(self):
        """Returns the current observation, which is the log10 of the envelope values,
        every lag_spacing-th value of history, newest first, float32."""
        h = list(self.history)
        obs = np.array(h[-1::-self.lag_spacing], dtype=np.float32)
        return self._normalise(obs)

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

    def test():
        seed = 0
        env, env_cfg = make_train_env(seed)
        env = BetaEnvelopeEncoder(env, env_cfg)
        s, info = env.reset()
        print(s)
        s2, _, _, _, _ = env.step([1])
        print(s2)

    def measure_mean_std(seeds, ep_len=5555):
        seed = 0
        n_lags = 13
        env, env_cfg = make_train_env(seed)
        env = BetaEnvelopeEncoder(env, env_cfg, n_lags=n_lags)


        obs = np.zeros((len(seeds), ep_len, n_lags))
        for seed in seeds:
            env.reset(seed=seed)
            print(f"seed {seed}")
            for i in range(ep_len):
                if i % 1000 == 0:
                    print(f"> step {i}")
                s, _, _, _, _ = env.step([0])
                obs[seed, i] = s
        print(obs)
        print(obs.mean(), obs.std())


        # save obs to csv: one row per (seed, step), columns = seed, step, lag_0..lag_{n-1}
        n_seeds = len(seeds)
        seed_col = np.repeat(np.arange(n_seeds), ep_len)
        step_col = np.tile(np.arange(ep_len), n_seeds)
        flat = np.column_stack([seed_col, step_col, obs.reshape(n_seeds * ep_len, n_lags)])
        header = ",".join(["seed", "step"] + [f"lag_{k}" for k in range(n_lags)])
        np.savetxt("beta_envelope_obs.csv", flat, delimiter=",", header=header, comments="",
                   fmt=["%d", "%d"] + ["%.6f"] * n_lags)
        print("saved obs to beta_envelope_obs.csv")

    measure_mean_std(range(10), ep_len=5555)
