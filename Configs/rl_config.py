from dataclasses import dataclass, asdict, fields

# Base RL config to inherit from
@dataclass(frozen=True)
class RLConfig:
    seed:               int   = 0

    # ----------------------------------------------------------------------
    # Directories
    # ----------------------------------------------------------------------
    log_dir:            str   = "Contribution/logs/"
    tb_dir:             str   = "Contribution/logs/tensorboard/"
    model_dir:          str   = "Contribution/models/"

    # ----------------------------------------------------------------------
    # Training params
    # ----------------------------------------------------------------------
    total_timesteps:    int   = 2_400_000
    encoder:            str   = "beta_envelope"
    reward_fn:          str   = "my_bbpow_th"   # bbpow_action or temp_const_action or bbpow_threth_action or my_bbpow_th

    # ----------------------------------------------------------------------
    # Evaluation params
    # ----------------------------------------------------------------------
    n_eval_envs:        int   = 5
    episodes_per_env:   int   = 2
    paper_eval_seed:    int   = 228                     # The paper uses this seed
    recording:          bool  = True

    # ----------------------------------------------------------------------
    # Baseline params
    # ----------------------------------------------------------------------
    hf_dbs_amplitude:   float = 1.0                     # [-1,1] scaled to dbs action bounds: i.e. 1.0 = 5.0 V
    dbs_off_bbpow_mean: float = 0.012533075525314654    # DBS-off beta band power mean [units]
    dbs_off_bbpow_std:  float = 0.0028098064659881823   # DBS-off beta band power std
    hf_dbs_energy_mean: float = 5555.00                 # HF-DBS stimulation energy mean


    def get_rl_params(self):
        """Only the parameters specific to this model type."""
        shared = {f.name for f in fields(RLConfig)}
        return {k: v for k, v in asdict(self).items() if k not in shared}

# RL config for the SAC model
@dataclass(frozen=True)
class SACConfig(RLConfig):
    """SB3 defaults, so nothing extra yet."""

# RL config for the Rivest model
@dataclass(frozen=True)
class RivestConfig(RLConfig):
    # ----------------------------------------------------------------------
    # Rivest Model Parameters
    # ----------------------------------------------------------------------
    # General
    n_hidden:           int   = 32
    gamma:              float = 0.99
    r_avg_rate:         float = 0.001
    action_space:       tuple = (-1.0, -0.5, 0.0, 0.5, 1.0)  # possible actions - discretised, should be scaled to [-1, 1], in env *5 -> [-5, 5]
    log_steps_max:      int  = 9999999

    # Exploration
    exploration_type:   str  = "boltzmann"             # "optimistic" or "boltzmann"
    expl_temperature:   float = 5.0

    # Actor/Critic
    actor_init:         float = 0.0                     # Initial action weights: not mentioned in the paper but if they're equal all actions start equally likely
    actor_lr:           float = 0.01                    # Actor learning rate
    actor_lambda:       float = 0.98                    # add eligibility traces if lambda > 0
    critic_init:        float = 0.0                     # "The initial weights are all equal and non-negative in order to obtain an initial optimist policy" (section 3.1, Rivest et al. 2004)
    critic_bias_init:   float = 500.0                   # initial value for the critic bias: higher encourages exploration for longer
    critic_lr:          float = 0.01                    # Critic learning rate
    critic_gradient:    str   = "semi-gradient"              # "residual" or "semi-gradient", the paper uses "residual"
    actor_critic_biases: bool  = True                    # Whether to use biases in the actor and critic networks

    # Cortex
    cortex_lr:          float = 0.001                    # Cortex learning rate
    cortex_fixed_steps:   int = 0                       # the number of starting steps to fix the cortex
    cortex_gamma:       float = 0.0                     # = 0 for e-gradient(0) in the paper
    cortex_gradient:    str   = "full"                  # "full" for the full gradient, otherwise it drops v like in the paper.
    inhibition_rate:    float = 0.01                    # Inhibition rate: how sensitive the moving average is to new inputs
    inhibition_type:    str   = "independent"                # shared or independent: Inhibition affects all neurons or independently
    cortex_biases:      bool  = False                    # Whether to use biases in the cortex network
    cortex_biases_std:  float = 2                    # Standard deviation of cortex biases

CONFIGS = {
    "sac": SACConfig,
    "rivest": RivestConfig,
}

def get_rl_config(model, **overrides):
    """Build the config for a model. Overrides that are None are ignored."""
    overrides = {k: v for k, v in overrides.items() if v is not None}
    return CONFIGS[model.lower()](**overrides)
