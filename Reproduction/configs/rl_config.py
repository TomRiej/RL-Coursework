

rl_params = {
    'rand_seed':        0,

    # Directories
    'log_dir':          "Reproduction/logs/",
    'tb_dir':           "Reproduction/logs/tensorboard/",
    'model_dir':        "Reproduction/models/",

    # Training params
    'total_timesteps':  500_000,
    # 'save_freq':        50_000,
    # 'eval_freq':        50_000,

    # Evaluation params
    'n_eval_envs':      2,
    'episodes_per_env': 1,
    'paper_eval_seed':  228,    # The paper uses this seed

    # Baseline params
    'HF-DBS_amplitude': 1.0,       # [-1,1] scaled to dbs action bounds: i.e. 1.0 = 5.0 V
    'DBS-OFF_Beta_band_power_mean': 0.012533075525314654,    # [units]
    'DBS-OFF_Beta_band_power_std': 0.0028098064659881823,
    'HF-DBS_Stimulation_Energy_mean': 5555.00,
}

def get_rl_params():
    return rl_params
