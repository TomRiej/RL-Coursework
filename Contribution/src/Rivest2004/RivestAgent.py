import os
import csv
import time
import json
import logging
import numpy as np
from dataclasses import asdict

# importing progress bar
from tqdm.rich import tqdm
import warnings
from tqdm import TqdmExperimentalWarning
warnings.filterwarnings("ignore", category=TqdmExperimentalWarning) # Hide a warning

from Contribution.src.Rivest2004.RivestPolicy import RivestPolicy

logger = logging.getLogger(__name__)

class RivestAgent:
    def __init__(self, env, cfg, seed=0, tensorboard_log=None,
                 verbose=1):
        # Basic setup
        self.env = env
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Initialise policy
        if cfg.encoder == "beta_envelope":
            # beta envelope has shape (n_inputs,)
            n_inputs = env.observation_space.shape[0]
        else:
            # raw inputs have shape (1, n_inputs)
            n_inputs = env.observation_space.shape[1]   # TODO: maybe process raw inputs
        n_actions = len(cfg.action_space)
        self.policy = RivestPolicy(cfg, self.rng, n_inputs, n_actions)
        self.action_space = cfg.action_space

        # Agent progress
        self.n_timesteps = 0
        self.n_episodes = 0
        self.tb_file = None
        self.writer = None

    def _onehot_to_action(self, one_hot):
        """Convert a one-hot encoded action to the corresponding action space value.
        The env expects an iterable of actions, so we wrap the result in a list."""
        return [np.dot(one_hot, self.action_space)]

    def _cortex_similarity(self):
        """Pairwise cosine similarity between cortex neurons (rows of U).
        Rows are unit-norm, so cos(u_i, u_j) = u_i . u_j."""
        S = self.policy.U @ self.policy.U.T

        off_diag = S[~np.eye(S.shape[0], dtype=bool)]
        return {
            "S": S,
            "mean_cos": float(off_diag.mean()),
            "mean_abs_cos": float(np.abs(off_diag).mean()),
            "max_cos": float(off_diag.max()),
        }

    def predict(self, s, **kwargs):
        """Predict the action to take given the current state following the policy."""
        fwd = self.policy.forward(s)
        onehot_action = self.policy.act(fwd)
        return [self._onehot_to_action(onehot_action)], {}    # eval expects action list, states

    def _setup_tb(self, tb_log_name):
        log_path = self.cfg.tb_dir + tb_log_name + ".csv"
        self.tb_file = open(log_path, "w", newline="")
        self.writer = csv.writer(self.tb_file)
        self.writer.writerow(["episode", "timestep", "ep_return", "ep_length",
                             "td_err_mean", "td_error_sq_mean", "wall_time",
                             "mean_cos", "mean_abs_cos", "max_cos",
                             "h_mean", "f_prime", "frac_sat", "entropy"])

    def _setup_logging(self, file_name):
        logging.basicConfig(filename=self.cfg.log_dir + "train/" + file_name + ".log",
                            level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s")

    def _calc_and_write_metrics(self, n_time, ep_return, ep_deltas,
                                ep_h, ep_len, n_sat, start_time, actions,
                                entropy, between_eps=False):
        # calculate metrics
        td_sq_mean = float(np.mean(np.square(ep_deltas)))
        td_mean = float(np.mean(ep_deltas))
        h = np.array(ep_h)
        f_prime = np.mean(h * (1-h))
        cos_sim = self._cortex_similarity()
        frac_sat = float(n_sat/ep_len)
        entropy = np.mean(entropy)

        # Write to tensorboard
        self.writer.writerow([self.n_episodes, n_time, float(ep_return),
                                         ep_len, td_mean, td_sq_mean, time.time() - start_time,
                                         cos_sim["mean_cos"], cos_sim["mean_abs_cos"], cos_sim["max_cos"],
                                         h.mean(), f_prime, frac_sat, entropy])
        self.tb_file.flush()

        # write to log
        if between_eps:
            return

        # write only to the logger if not the first episode
        w = 27
        logger.info(f"Episode {self.n_episodes}:")
        logger.info(f"{'Time elapsed:':<{w}}{time.time() - start_time:.2f} seconds")
        logger.info(f"{'Actions:':<{w}}" + "\t".join([f"{a*5}: {actions.count(a)}," for a in self.action_space]))
        logger.info(f"{'Return:':<{w}}{ep_return:.0f}")
        logger.info(f"{'TD error mean:':<{w}}{td_mean}")
        logger.info(f"{'TD error squared mean:':<{w}}{td_sq_mean}")
        logger.info(f"{'Cortex similarity:':<{w}}{cos_sim['mean_cos']:.4f}")
        if cos_sim["mean_cos"] >= 0.7:
            logger.warning(f"Cortex features are too similar to each other!")
        if self.cfg.cortex_biases:
            logger.info(f"{'Cortex bias mean:':<{w}}{float(np.mean(self.policy.b)):.4f}")
            logger.info(f"{'Cortex bias std:':<{w}}{float(np.std(self.policy.b)):.4f}")
        if self.cfg.actor_critic_biases:
            logger.info(f"{'Critic bias:':<{w}}{float(self.policy.v[-1]):.4e}")
            logger.info(f"{'Actor bias mean:':<{w}}{float(np.mean(self.policy.W[:, -1])):.4e}")
            logger.info(f"{'Actor bias std:':<{w}}{float(np.std(self.policy.W[:, -1])):.4e}")

        logger.info(f"{'mean h':<{w}}{float(h.mean()):.4f}")
        logger.info(f"{'fraction saturated':<{w}}{frac_sat:.2f}")
        logger.info(f"{'f_prime':<{w}}{float(f_prime):.4f}")

        logger.info("--"*30)

    def learn(self, total_timesteps, tb_log_name="", progress_bar=True):
        num_timesteps = 0
        start_time = time.time()
        pbar = tqdm(total=total_timesteps, disable=not progress_bar)
        self._setup_tb(tb_log_name)
        self._setup_logging(tb_log_name)

        # The first environment reset is seeded.
        state, _ = self.env.reset(seed=self.seed)

        # Episode state
        episode_return = 0.0
        episode_length = 0
        cum_frac_neurons_saturated = 0.0
        episode_deltas = []
        episode_h = []
        episode_entropy = []
        actions = []

        # Training loop
        try:
            while num_timesteps < total_timesteps:
                # 1) act: Winner takes all
                fwd = self.policy.forward(state)
                onehot_action = self.policy.act(fwd)
                action = self._onehot_to_action(onehot_action)

                # 2) step the environment with chosen action
                state2, reward, terminated, truncated, info = self.env.step(action)
                fwd2 = self.policy.forward(state2)

                # 3) learn from r_{t+1} s_t, a_t, s_{t+1},
                delta = self.policy.update(reward, fwd, onehot_action, fwd2,
                                           fix_cortex=(num_timesteps < self.cfg.cortex_fixed_steps))
                if np.abs(delta) > 10000:
                    logger.warning(f"Delta is very high: {delta:.2f} (episode {self.n_episodes}, step {episode_length})")
                    raise ValueError("Delta is too high: preventing overflow")

                # 4) update episode state for graphing and debugging
                num_timesteps += 1
                episode_length += 1
                episode_return += reward
                actions.append(action[0])
                episode_deltas.append(delta)
                episode_h.append(fwd["h"])
                cum_frac_neurons_saturated += (np.sum(fwd["h"] > 0.95) + np.sum(fwd["h"] < 0.05)) / len(fwd["h"])
                episode_entropy.append(self.policy.get_entropy(fwd["Q(s, .)"]))

                pbar.update(1)


                # 5) check if episode is done and calculate metrics (terminated with thechnically never be True)
                done = terminated or truncated

                # For the first few episodes, write metrics per step (running averages)
                if not done and num_timesteps <= self.cfg.log_steps_max:
                    self._calc_and_write_metrics(num_timesteps, episode_return, episode_deltas,
                                            episode_h, episode_length, cum_frac_neurons_saturated,
                                            start_time, actions, episode_entropy, between_eps=True)
                if done:
                    # write metrics to tensorboard and log
                    self._calc_and_write_metrics(num_timesteps, episode_return, episode_deltas,
                                            episode_h, episode_length, cum_frac_neurons_saturated,
                                            start_time, actions, episode_entropy)
                    self.n_episodes += 1

                    # Plot the actions over time in the episode:
                    # import matplotlib.pyplot as plt
                    # plt.plot(actions)
                    # plt.show()

                    state, _ = self.env.reset()
                    self.policy.reset_traces()
                    episode_return = 0.0
                    episode_length = 0
                    cum_frac_neurons_saturated = 0.0
                    episode_deltas = []
                    episode_h = []
                    actions = []

                # Very important, easy to overlook!
                else:
                    state = state2
        finally:
            pbar.close()
            self.tb_file.close()


    def save(self, path):
        """Save the agent's policy to a .npz file.
        a .npz file is a compressed numpy file format.

        Only information needed for .predict() is saved:
        we will only be loading the model for inference, not training.

        As for rng seeds, there are 2 options:
        [option 1]
        We could save the rng state if we want the
        rng stream to be continued from training onwards.
        [option 2]
        We save the seed from training, reseed the rng stream with this.
        => Both methods will give reproducible results. Option 2 is simpler.
        """
        # ensure path ends with .npz
        path = path if path.endswith(".npz") else path + ".npz"
        # create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # save policy
        model_dict = self.policy.get_policy()
        model_dict["seed"] = self.seed
        model_dict["cfg"] = json.dumps(asdict(self.cfg))
        np.savez(path, **model_dict)

    @classmethod
    def load(cls, path):
        """Load a saved model from a .npz file.
        This model should only be used for inference, not training."""
        from Configs.rl_config import RivestConfig
        # ensure path ends with .npz
        path = path if path.endswith(".npz") else path + ".npz"
        # load model weights & seed
        with np.load(path) as data:
            U, v, W, b = data["U"], data["v"], data["W"], data["b"]
            seed = int(data["seed"])
            cfg = RivestConfig(**json.loads(data["cfg"].item()))

        agent = cls.__new__(cls)
        agent.cfg = cfg
        agent.seed = int(seed)
        agent.rng = np.random.default_rng(agent.seed)
        agent.action_space = cfg.action_space
        agent.policy = RivestPolicy.load(U, v, W, b, agent.rng, cfg)

        return agent




if __name__ == "__main__":
    from Reproduction.src.train_model import make_train_env
    from Reproduction.configs.rl_config import RivestConfig

    env, cfg = make_train_env(seed=0)
    rl_cfg = RivestConfig()
    agent = RivestAgent(env, rl_cfg, seed=1)

    agent.learn(total_timesteps=500)
    agent.save(rl_cfg.model_dir + "test")
    model = RivestAgent.load(rl_cfg.model_dir + "test.npz")
    s, _ = env.reset()
    print(model.predict(s))

    print("done")
