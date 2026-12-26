import numpy as np

# --------------- Activation functions ---------------
def sigmoid(a):
    """f in the paper: logistic sigmoid, output in (0, 1)."""
    return 1.0 / (1.0 + np.exp(-a))


def sigmoid_deriv(a):
    """f'(a) = f(a) (1 - f(a)). Needed by the e-gradient hidden rule."""
    s = sigmoid(a)
    return s * (1.0 - s)

# ----------------- RivestPolicy class -----------------
class RivestPolicy:
    """Implements the Rivest policy from Rivest et al. 2004.
    Naming conventions follow figure 1 in the paper:
    Args:
        cfg: (DataClass) rl config
        rng: (np.random.Generator) seeded random number generator
        n_inputs: (int) number of input features - derived from observation space
        n_actions: (int) number of output actions - derived from discretised action space
    """
    def __init__(self, cfg, rng, n_inputs, n_actions):
        self.cfg = cfg
        self.rng = rng

        self.n_inputs = n_inputs
        # self.n_hidden = cfg.n_hidden      # Not needed, as we can access the config
        # self.n_actions = n_actions        # Not needed, not used ouside contructor

        # Weights for Cortex
        self.U = self.rng.standard_normal((cfg.n_hidden, n_inputs))
        self._normalise_U_rows()

        if cfg.cortex_biases:
            self.b = self.rng.standard_normal(cfg.n_hidden) * self.cfg.cortex_biases_std

        # num inputs for actor and critic
        n_z = n_inputs + cfg.n_hidden
        n_z += 1 if cfg.actor_critic_biases else 0

        # Weights for critic
        self.v = np.full((n_z), cfg.critic_init)
        if cfg.actor_critic_biases and cfg.exploration_type == 'optimistic':
            self.v[-1] = cfg.critic_bias_init

        # Weights for actor
        self.W = np.full((n_actions, n_z), cfg.actor_init)
        self.e_W = np.zeros_like(self.W)
        if cfg.actor_lambda > 0 and cfg.critic_gradient != 'semi-gradient':
            raise ValueError("actor_lambda is only supported with semi-gradient critic_gradient")

        self.q_bar = None # todo rename to q_avg for consistency and clarity?
        self.r_avg = 0

    def _normalise_U_rows(self) -> None:
        """Normalise the rows of U to have unit norm.
        Features can rotate, but not blow up or shrink."""
        norms = np.linalg.norm(self.U, axis=1, keepdims=True)
        self.U /= np.maximum(norms, 1e-12)  # prevent division by zero

    def _update_q_avg(self, q):
        """Update the moving average of q."""
        if self.q_bar is None:
            self.q_bar = q
        else:
            self.q_bar += self.cfg.inhibition_rate * (q - self.q_bar)

    def _update_r_avg(self, r):
        """
        Design choices:
            [Option 1]: Moving average of all samples since the start
            [Option 2]: Moving averge of the last n steps
            [Option 3]: Exp. moving average with hyperparameter
            [Option 4:] Use TD Error to update r_avg

        Option 3 is implemented for simplicity, to test if reward centering makes a difference.
        """
        self.r_avg += self.cfg.r_avg_rate * (r - self.r_avg)

    def _update_moving_avg(self, q, r) -> None:
        self._update_q_avg(q)
        self._update_r_avg(r)

    def _choice_to_onehot(self, choice, q):
        """Convert the choice to a one-hot encoded action."""
        onehot_action = np.zeros_like(q)
        onehot_action[choice] = 1
        return onehot_action

    def _winner_take_all(self, q):
        """Winner takes all rule to choose the action"""
        # Get indecies of winners
        winners = np.flatnonzero(q == q.max())
        # if there are multiple winners, choose one at random
        winner = self.rng.choice(winners)
        # make a one-hot encoded action
        return self._choice_to_onehot(winner, q)

    def _softmax(self, q):
        """π(a|s): the same maths as _boltzmann, but returns the probabilities."""
        safe_q = q - q.max()
        exp_q = np.exp(safe_q / self.cfg.expl_temperature)
        return exp_q / exp_q.sum()

    def _boltzmann(self, q):
        """Boltzmann exploration rule to choose the action."""
        policy = self._softmax(q)
        return self._choice_to_onehot(self.rng.choice(len(policy), p=policy), q)

    def _q_to_onehot(self, q):
        """Convert Q(s, .) to a one-hot encoded action."""
        if self.cfg.exploration_type == 'boltzmann':
            return self._boltzmann(q)
        else:
            return self._winner_take_all(q)

    def reset_traces(self):
        """Resets the eligibility traces for the actor and critic."""
        self.e_W = np.zeros_like(self.W)
        # self.e_v = np.zeros_like(self.v)

    def forward(self, s_t):
        """
        Forward pass through the network structure.
        state -> inputs -> hidden cortex
        z is the concatenation of inputs and cortex outputs
        critic uses z to estimate V(s)
        actor uses z to choose actions

        """
        # Ensure s_t is a 1D array
        s_t = s_t.squeeze()
        if s_t.ndim != 1:
            raise ValueError(f"s_t shape: {s_t.shape} is not a 1D array.")

        x = s_t             # (2340,) -> (n_inputs,)
        pre_h = self.U @ x  # (n_hidden, n_inputs) @ (n_inputs,) -> (n_hidden,)

        if self.cfg.cortex_biases:
            pre_h += self.b

        h = sigmoid(pre_h)
        z = np.concatenate([x, h])  # (n_inputs,) + (n_hidden,) -> (n_inputs + n_hidden,)

        if self.cfg.actor_critic_biases:
            z = np.concatenate([z, [1]])

        return {
            "V(s)":     self.v @ z, # Technically V(z_t) but z_t is derived from s_t
            "Q(s, .)":  self.W @ z,
            "x":        x,
            "U@x":      pre_h,
            "h":        h,
            "z":        z,
            "q":        np.mean(h),
        }

    def act(self, fwd):
        """Determines the action to take from the forward pass.
        Exploration included based on cfg.exploration_type.
        Args:
            s_t: The current state.
        Returns:
            The action to take in a one-hot encoded format.
        """
        return self._q_to_onehot(fwd['Q(s, .)'])

    def td_error(self, v_t, v_tp1, reward):
        """
        Compute the TD error for the given state transition and reward:
        The paper calls this e_t.
        Episode is never done, therefore no termination condition needed.
        Args:
            v_t: V(s_t) - the value of the current state
            v_tp1: V(s_t+1) - the value of the next state
            reward: The reward received for transitioning from s_t to s_t+1.
        Returns:
            The TD error for the given state transition and reward.
        """
        return reward - self.r_avg + self.cfg.gamma * v_tp1 - v_t

    def update_critic(self, td_error, z_t, z_tp1):
        """
        Update the critic's weights v in place so V(z_t) moves towards the target:

        [Option 1]
        The paper uses the full "residual" gradient of E = e_t^2 (or in our case, td_error^2)
        delta_v = critic_lr * td_error * (z_t - gamma * z_tp1)
        where:
            delta_v:    The change in the critic's weights
            critic_lr:  The critic learning rate
            gamma:      The discount factor
            td_error:   The TD error for the given state transition and reward
            z_t:        The current state
            z_tp1:      The next state

        [Option 2]
        In the course we learnt semi-gradient TD(0) learning, which is popular in RL literature:
        delta_v = critic_lr * td_error * z_t
        Only uses the first term from option 1, treating the next state z_tp1 as a fixed target

        I give the option to choose either, using cfg.critic_gradient.
        """
        if self.cfg.critic_gradient == "residual":
            delta_v = self.cfg.critic_lr * td_error * (z_t - self.cfg.gamma * z_tp1)
        elif self.cfg.critic_gradient == "semi-gradient":
            delta_v = self.cfg.critic_lr * td_error * z_t
        else:
            raise ValueError(f"Invalid critic gradient: {self.cfg.critic_gradient}")

        self.v += delta_v

    def update_actor(self, td_error, fwd_t, onehot_action):
        """
        Update the actor's weights W in place to reinforce/reduce the action
        based on the dopamine td_error
        [Option 1]: winner takes all (paper)
        ΔW = actor_lr * δ * onehot_action ⊗ z_t

        [Option 2]: With eligibility trace: λ
        ΔW = α * δ * (γλ * e_W + (onehot_action - π_t) ⊗ z_t)
        Credit = (action taken - action expected) x state, so actions that are
        chosen all the time (like 0 V) don't build up trace for free.
        where:
            ΔW:             The change in actor weights,
            actor_lr (α):       The actor learning rate,
            td_error (δ):   The TD error for the given state transition and reward,
            onehot_action:  One-hot encoded action taken at time t,
            z_t:            The current state,
            decay (γλ):     The decay factor for the eligibility trace
            e_W:            The eligibility trace for the actor,
        """
        # compute trace
        decayed_trace = self.cfg.gamma * self.cfg.actor_lambda * self.e_W
        #               (n_actions, n_z)

        # compute current gradient
        if self.cfg.exploration_type == "boltzmann":
            pi_t = self._softmax(fwd_t["Q(s, .)"])
            current_gradient = np.outer(onehot_action - pi_t, fwd_t['z'])
        else:
            current_gradient = np.outer(onehot_action, fwd_t['z'])
        #                      (n_actions, n_z)

        # update eligibility trace and weights
        self.e_W = decayed_trace + current_gradient
        delta_W = self.cfg.actor_lr * td_error * self.e_W
        self.W += delta_W

    def _get_cortex_v(self):
        """ Finds the entires of v that are relevant for U (the cortex)
        (i.e. only the weights in v that receive inputs from the cortex)
        Should have shape: (x_hidden,)
        """
        if self.cfg.actor_critic_biases:
            # remove the extra bias input as well
            relevant_v = self.v[self.n_inputs:-1]
        else:
            relevant_v = self.v[self.n_inputs:]
        # assert(relevant_v.shape == (n_hidden,)) ??
        return relevant_v

    def _cortex_gradient(self, td_error, fwd_t, fwd_tp1):
        f_prime_t   = sigmoid_deriv(fwd_t["U@x"])
        f_prime_tp1 = sigmoid_deriv(fwd_tp1["U@x"])
        #           =            f'((n_hidden, n_inputs) @ (n_inputs,))
        #           =            f'((n_hidden,))
        #           => (n_hidden,)

        if self.cfg.cortex_gradient == "full":
            v = self._get_cortex_v()
            term_t   =  (v * f_prime_t)
            term_tp1 =  (v * f_prime_tp1)
            #        =  (n_hidden,) * (n_hidden,)
            #        => (n_hidden,)
        else:
            term_t   = f_prime_t
            term_tp1 = f_prime_tp1

        term_t_x   = np.outer(term_t, fwd_t['x'])
        term_tp1_x = np.outer(term_tp1, fwd_tp1['x'])
        #          =  (n_hidden,) OUTER (n_inputs,)
        #          => (n_hidden, n_inputs)

        return self.cfg.cortex_lr * td_error * (term_t_x - self.cfg.cortex_gamma * term_tp1_x)
        #      scalar             * scalar   * ((n_hidden, n_inputs) - scalar * (n_hidden, n_inputs))
        #   => (n_hidden, n_inputs): GOOD

    def _cortex_inhibition(self, fwd_tp1):
        if self.cfg.cortex_gradient == "full":
            # no need for inhibition if we use the full cortex gradient
            return 0

        if self.cfg.inhibition_type == "shared":
            return self.cfg.cortex_lr * (self.q_bar - fwd_tp1["q"]) * fwd_tp1["x"]
            #      scalar             * (scalar     - scalar)       * n_inputs
            # => (n_inputs,) : not ideal, the same signal is broadcast to all neurons in cortex

        elif self.cfg.inhibition_type == "independent":
            f_prime_tp1_x = np.outer(sigmoid_deriv(fwd_tp1["U@x"]), fwd_tp1['x'])
            #             =  f'((n_hidden,)) OUTER (n_inputs,)
            #             => (n_hidden, n_inputs)
            return self.cfg.cortex_lr * (self.q_bar - fwd_tp1["q"]) * f_prime_tp1_x
            #      scalar             * (scalar     - scalar)       * (n_hidden, n_inputs)
            # => (n_hidden, n_inputs): GOOD

        print(f"Unknown inhibition type:{self.cfg.inhibition_type}. Defaulting to 0")
        return 0

    def _cortex_bias_gradient(self, td_error, fwd_t, fwd_tp1):
        return self.cfg.cortex_lr * td_error * (sigmoid_deriv(fwd_t["U@x"]) - self.cfg.cortex_gamma * sigmoid_deriv(fwd_tp1["U@x"]))
        #               scalar             * scalar   * (n_hidden,)
        # => (n_hidden,): GOOD

    def update_cortex(self, td_error, fwd_t, fwd_tp1):
        """
        Update the cortex's weights U in place to minimise td_error^2
        The paper mentions various methods: Fixed, ICA, and gradient. I implemented only gradient.

        The full gradient is given by 2e_t[gamma v_i f'(u_i x_t+1)x_t+1 - v_i f'(u_i x_t)x_t]
        The paper drops v_i (treats it as a constant) because it is a value
        that they deem neurologically infeasible: it is in another part of the brain.
        The option to use the full gradient has also been added after we've seen that
        dropping this term doesn't work for purely negative rewards.

        Negating, adding a lr and dropping v_i leads to
        delta u_i = cortex_lr * td_error * (f'(u_i x_t)x_t - cortex_gamma * f'(u_i x_t+1)x_t+1)
        This update would mean neurons with similar inputs have near identical nudges and drift
        towards the same feature.

        Thus, the paper adds an extra term it calls an inhibitory neuron.
        This term encourages the cortex neurons to minimise their covariance. (see paper for details)
        The final update is given by:
        delta u_i = cortex_lr * td_error * (f'(u_i x_t)x_t - cortex_gamma * f'(u_i x_t+1)x_t+1) + cortex_lr * (q_bar - q_t+1)x_t+1

        I also added an addition to the paper here: the inhibition term only partly accomplishes
        what the paper wants, but it cannot steer two similar neurons to different directions if
        the inhibition term is applied to all neurons. scaling each neuron's update by its
        own sensitivity could help this. TO BE TESTED.
        """
        # update weights
        gradient_term = self._cortex_gradient(td_error, fwd_t, fwd_tp1)
        inhibition_term = self._cortex_inhibition(fwd_tp1)
        self.U += gradient_term + inhibition_term
        self._normalise_U_rows()

        # update biases
        if self.cfg.cortex_biases:
            self.b += self._cortex_bias_gradient(td_error, fwd_t, fwd_tp1)

    def update(self, r: float, fwd_t: dict, onehot_action: np.ndarray, fwd_tp1: dict, fix_cortex=False) -> float:
        """
        Update the policy based on the given state transition and reward.
        There is no terminal state in DBS-Gym, so termination conditions not used!
        Args:
            r (float): reward
            fwd_t (dict): forward pass output at time t
            onehot_action (np.ndarray): one-hot encoded action taken at time t
            fwd_tp1 (dict): forward pass output at time t+1
            fix_cortex (bool): whether to update the cortex or not: if True, the cortex weights are not updated.
        """
        td_error = self.td_error(fwd_t["V(s)"], fwd_tp1["V(s)"], r)
        self._update_moving_avg(fwd_tp1["q"], r)
        # Cortex must be updated before V is, otherwise cortex update uses new V.
        if not fix_cortex:
            self.update_cortex(td_error, fwd_t, fwd_tp1)
        self.update_actor(td_error, fwd_t, onehot_action)
        self.update_critic(td_error, fwd_t["z"], fwd_tp1["z"])
        return td_error

    def get_entropy(self, q):
        pi = self._softmax(q)
        return -np.sum(pi * np.log(pi + 1e-12)) # small epsilon to avoid log(0)

    def get_policy(self):
        """Returns a dictionary of the policy weights for .predict() call.
        Other information is unneeded and ommitted,
        since i will never use load to train the model further, only evaluate."""
        if self.cfg.cortex_biases:
            b = self.b
        else:
            b = []

        return {
            "U": self.U,
            "v": self.v,
            "W": self.W,
            "b": b,
        }

    @classmethod
    def load(cls, U, v, W, b, rng, cfg):
        """Loads an inference-only policy from a saved model
        Skips the __init__ call, as we're only using the policy for inference."""
        # Check shapes
        # n_hidden, n_inputs = U.shape
        # n_actions = W.shape[0]
        # if v.shape != (n_inputs + n_hidden,):
        #     raise ValueError(f"v shape {v.shape} doesn't match U shape {U.shape}")
        # if W.shape != (n_actions, n_inputs + n_hidden):
        #     raise ValueError(f"W shape {W.shape} doesn't match U shape {U.shape}")



        # Skip __init__ call
        policy = cls.__new__(cls)
        policy.rng = rng
        policy.U = U
        if b is not None:
            policy.b = b
        policy.v = v
        policy.W = W
        policy.cfg = cfg
        return policy



# if __name__ == "__main__":
#     from Reproduction.src.train_model import make_train_env
#     from Reproduction.configs.rl_config import RLConfig
#
#     n_inputs = 2340 # should be derived from observation space
#     n_actions = 5   # should be derived from action space
#
#     env, env_cfg = make_train_env(seed=0)
#     rl_cfg = RLConfig()
#     rng = np.random.default_rng(0)
#     policy = RivestPolicy(rl_cfg, rng=rng, n_inputs=n_inputs, n_actions=n_actions)
#
#     obs, _ = env.reset()
#     s2, reward, done, truncated, info = env.step([0])
#     output = policy.update_cortex(0,0,0,0)
#     print(output)
