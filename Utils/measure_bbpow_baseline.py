import numpy as np
import pandas as pd
from dataclasses import asdict
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import stats

from environment.env import SpatialKuramoto

from Configs.env_config import EnvConfig, get_env_train_params
from Configs.rl_config import RLConfig



def make_train_env(seed, reward_fn):
    np.random.seed(seed)
    env_cfg = get_env_train_params(seed=seed, reward_func=reward_fn)
    env = SpatialKuramoto(asdict(env_cfg))
    return env, env_cfg


def plot_bbpow_th_reward(env, cfg, seeds, ep_len=5555):
    """
    Plot the bbpow and reward over time.

    Before running, you must edit environment/env.py
    in function reward_my_bbpow_th change the return to:
    return [reward, bbpow, np.abs(float(action_value[0]))]
    """
    mean = cfg.bbpow_mean
    th = cfg.bbpow_threshold
    rows = []
    for seed in seeds:
        print(f"Seed: {seed}")
        env.reset(seed=seed)
        for i in range(ep_len):
            if i % 100 == 0:
                print(f"\tStep: {i}")

            if i < ep_len // 3:
                action = [0]
            elif i < ep_len // 3 * 2:
                action = [0.5]
            else:
                action = [1]

            _, reward, _, _, _ = env.step(action)
            rows.append({'seed': seed, 'step': i, 'action': action[0],
                         'bbpow': reward[1], 'reward': reward[0]})

    results = pd.DataFrame(rows)
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()  # second y-axis on the right, sharing the x-axis

    # shade contiguous blocks of constant action (schedule is the same for every seed)
    sched = results[results['seed'] == results['seed'].iloc[0]]
    block_id = (sched['action'] != sched['action'].shift()).cumsum()
    a_max = max(results['action'].max(), 1e-9)
    for _, block in sched.groupby(block_id):
        a = block['action'].iloc[0]
        start, end = block['step'].iloc[0], block['step'].iloc[-1] + 1
        ax1.axvspan(start, end, color='grey', alpha=0.05 + 0.2 * a / a_max, lw=0, zorder=0)
        ax1.text((start + end) / 2, 1.0, f"action={a:g}", transform=ax1.get_xaxis_transform(),
                 ha='center', va='bottom', fontsize='small')

    for seed, df in results.groupby('seed'):
        line, = ax1.plot(df['step'], df['bbpow'], label=f"bbpow seed={seed}")
        ax2.plot(df['step'], df['reward'], linestyle='--', color=line.get_color(),
                 alpha=0.7, label=f"reward seed={seed}")

    ax1.axhline(mean, color='r', linestyle=':', label='bbpow mean')
    ax1.axhline(th, color='black', linestyle=':', label='bbpow threshold')

    ax1.set_xlabel("step")
    ax1.set_ylabel("bbpow (solid)")
    ax2.set_ylabel("reward (dashed)")
    # extra pad so the title sits above the action=… labels
    ax1.set_title(f"Beta-band power and reward under constant-amplitude stimulation\n"
                  f"({len(seeds)} seed{'s' if len(seeds) != 1 else ''}, {ep_len} steps)",
                  pad=20)

    # merge legends from both axes into one
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='best', fontsize='small')

    fig.tight_layout()

    save_fig(fig, f"bbpow_reward_vs_constant_action_{len(seeds)}seeds_{ep_len}steps.png")
    plt.show()

def plot_dbs_off_mean(env, seeds, ep_len=5555):
    """Run each seed with DBS off (action=[0]) and summarise the mean bbpow per seed.

    Left panel: raw per-seed bbpow traces (faint), each seed's mean (bold, same colour)
    and the mean of means with its 95% CI band.
    Right panel: one dot per seed mean, plus mean of means with 95% CI error bar.
    Returns the array of per-seed means.

    Before running, you must edit environment/env.py
    in function reward_my_bbpow_th change the return to:
    return [reward, bbpow, np.abs(float(action_value[0]))]
    """
    seeds = list(seeds)
    traces = np.zeros((len(seeds), ep_len))
    for k, seed in enumerate(seeds):
        print(f"Seed: {seed}")
        env.reset(seed=seed)
        for i in range(ep_len):
            if i % 1000 == 0:
                print(f"\tStep: {i}")
            _, reward, _, _, _ = env.step([0])
            traces[k, i] = reward[1]

    seed_means = traces.mean(axis=1)
    n = len(seed_means)
    grand_mean = seed_means.mean()
    if n > 1:
        sem = seed_means.std(ddof=1) / np.sqrt(n)
        half_ci = stats.t.ppf(0.975, df=n - 1) * sem
    else:
        sem = half_ci = np.nan

    fig, (ax, ax_pts) = plt.subplots(
        1, 2, figsize=(10, 4.5),
        gridspec_kw={'width_ratios': [5, 1.2], 'wspace': 0.08})
    colors = plt.cm.tab10(np.arange(n) % 10)
    steps = np.arange(ep_len)

    # raw runs in the background, each seed's own mean in the foreground
    for k, seed in enumerate(seeds):
        ax.plot(steps, traces[k], color=colors[k], alpha=0.25, lw=0.8)
        ax.axhline(seed_means[k], color=colors[k], lw=1.5, alpha=0.9)

    # mean of means with 95% CI band
    ax.axhline(grand_mean, color='k', lw=2.5, label=f"mean of means = {grand_mean:.6f}")
    if n > 1:
        ax.axhspan(grand_mean - half_ci, grand_mean + half_ci, color='k', alpha=0.15,
                   lw=0, label="95% CI")
    ax.set_xlim(0, ep_len - 1)
    ax.set_xlabel("step")
    ax.set_ylabel("bbpow")
    ax.legend(loc='upper right', fontsize='small')

    # zoomed strip of per-seed means (own y-axis, small jitter so overlapping dots stay visible)
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, n)
    ax_pts.scatter(jitter, seed_means, c=colors, s=30, edgecolors='k', lw=0.5, zorder=3)
    if n > 1:
        ax_pts.errorbar(0.45, grand_mean, yerr=half_ci, fmt='o', color='k',
                        capsize=4, ms=6, zorder=3)
    else:
        ax_pts.plot(0.45, grand_mean, 'ko', ms=6)
    ax_pts.set_xlim(-0.4, 0.8)
    ax_pts.set_xticks([0, 0.45], ["seed\nmeans", "mean\n±95% CI"], fontsize='small')
    ax_pts.yaxis.tick_right()
    ax_pts.yaxis.set_label_position('right')
    ax_pts.set_ylabel("mean bbpow (zoomed)")
    ax_pts.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax_pts.grid(axis='y', alpha=0.3)

    if n > 1:
        stats_txt = (f"mean = {grand_mean:.6f} ± {sem:.6f} (SEM)\n"
                     f"95% CI [{grand_mean - half_ci:.6f}, {grand_mean + half_ci:.6f}], n = {n}")
    else:
        stats_txt = f"mean = {grand_mean:.6f}, n = 1 (no CI)"
    fig.suptitle(f"Beta-band power with DBS off ({n} seed{'s' if n != 1 else ''}, {ep_len} steps)\n"
                 + stats_txt, fontsize='medium')
    print(stats_txt)

    save_fig(fig, f"bbpow_dbs_off_mean_{n}seeds_{ep_len}steps.png")
    plt.show()
    return seed_means

def save_fig(fig, name):
    fig_dir = Path(__file__).resolve().parent.parent / "Figures"
    fig_dir.mkdir(exist_ok=True)
    fig_path = fig_dir / name
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Saved figure to {fig_path}")


def main():
    seed = 0
    rl_cfg = RLConfig()
    env, cfg = make_train_env(seed, rl_cfg.reward_fn)

    # plot the reward and bbpow over time: EDIT REQUIRED (see docstring)
    # plot_bbpow_th_reward(env, cfg, seeds=range(1), ep_len=900)

    # plot the dbs off mean bbpow: EDIT REQUIRED (see docstring)
    plot_dbs_off_mean(env, seeds=range(10), ep_len=5555)







if __name__ == "__main__":
    main()
