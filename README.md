# RL-Coursework

Reinforcement learning coursework built on [DBS-Gym](https://github.com/NevVerVer/DBS-Gym). It reproduces the paper's SAC results and then trains our own models (starting with Rivest et al., 2004) on the same environment.

## Layout

```
DBS-Gym/            upstream repo, cloned separately (not tracked here, see Setup)
train.py            train a model: SAC or Rivest
eval.py             evaluate a saved model against the DBS-off / HF-DBS baselines
Configs/            env + RL configs used by train.py
  env_config.py       EnvConfig dataclass + get_env_train_params / get_env_eval_params
  rl_config.py        RLConfig: seeds, dirs, timesteps, eval + baseline numbers, Rivest hyperparams
Contribution/       our own models
  environment.yml     dbs-contrib conda env
  src/Rivest2004/     RivestAgent (training loop, save/load) + RivestPolicy (actor/critic/cortex)
Reproduction/       reproduction of the paper's SAC results (frozen)
  configs/            env + RL configs for the reproduction
  src/                train_model.py / eval_model.py
Utils/
  DBS_Gym_handler.py  env setup helpers
  DBS_plotter.py      live LFP + PSD plotting (slow)
  eval_progress.py    progress-bar wrapper for the paper's evaluation loop
  tb_dump.py          rebuild SB3 console tables from tensorboard logs
```

## Setup

Clone DBS-Gym into the repo root:

```bash
git clone https://github.com/NevVerVer/DBS-Gym
```

Our local copy has a speed-up in `DBS-Gym/environment/env.py`: one module-level `jax.jit` solver shared across all envs. It uses the same ODE term, solver, tolerances and `dt0`, so results should match a fresh clone, which will just run slower.

Create the conda environment:

```bash
mamba env create -f Contribution/environment.yml   # dbs-contrib
conda activate dbs-contrib
```

It installs DBS-Gym's pinned requirements plus `jax[cuda12]`, and adds `DBS-Gym/` to `PYTHONPATH` so `from environment.env import SpatialKuramoto` works from anywhere. The `PYTHONPATH` in `environment.yml` is an absolute path, so change it if you clone this repo somewhere else.

Logs and models are gitignored. Create the output folders before the first run:

```bash
mkdir -p Contribution/logs/{train,eval,tensorboard} Contribution/models
mkdir -p Reproduction/logs/{train,eval,tensorboard} Reproduction/models
```

## Usage

Run every command from the repo root.

### Training

```bash
python train.py --model sac    --seed 0 --total_timesteps 2400000
python train.py --model rivest --seed 0 --total_timesteps 100000
```

`--seed` and `--total_timesteps` are optional; defaults come from `Configs/rl_config.py`. The RL seed also sets the env seed. Outputs go to `Contribution/` and are named:

```
{model}_env0_{total_timesteps}_seed{seed}_{YYYYmmdd-HHMMSS}
```

- **SAC** (SB3 defaults) saves a `.zip`, logs to tensorboard, and writes the training tables into the log file when it finishes.
- **Rivest** saves a `.npz` and logs training progress to a CSV in the tensorboard dir.

### Evaluation

```bash
python eval.py --path Contribution/models/SAC_env0_2400000_seed0_<timestamp>.zip
```

`eval.py` reads the model type from the filename. It runs `n_eval_envs × episodes_per_env` episodes with the paper's eval seed (228), then logs beta-band power and stimulation energy as percentages of the DBS-off / HF-DBS baselines. To evaluate the HF-DBS baseline itself, pass a path in the same naming format, e.g. `--path HF-DBS_env0_0_seed0_baseline`.

> `eval.py` still uses the `Reproduction/` configs, so it only loads SAC and HF-DBS models for now. It writes its logs to `Reproduction/logs/eval/`.

### Reproduction

The original reproduction scripts stay frozen under `Reproduction/` and write to `Reproduction/logs` and `Reproduction/models`:

```bash
python -m Reproduction.src.train_model --seed 0 --total_timesteps 2400000
python -m Reproduction.src.eval_model  --path Reproduction/models/<model>.zip
```

### Tensorboard

```bash
tensorboard --logdir Contribution/logs/tensorboard
python Utils/tb_dump.py <run dir>   # print the logged SB3 tables as text
```
