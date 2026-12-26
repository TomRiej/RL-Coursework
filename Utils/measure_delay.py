import numpy as np
from dataclasses import asdict
from environment.env import SpatialKuramoto
from Configs.env_config import EnvConfig, get_env_train_params
from Configs.rl_config import get_rl_config

def make_train_env(seed, reward_fn):
    np.random.seed(seed)
    env_cfg = get_env_train_params(seed=seed, reward_func=reward_fn)
    env = SpatialKuramoto(asdict(env_cfg))
    return env, env_cfg

def converge_and_measure(env, delay):
    # constant -5V until low bbpow: below threshold
    conv_i = 0
    prev_reward = -1
    while prev_reward < 0:
        conv_i += 1
        _, reward, _, _, _ = env.step([-1])
        prev_reward = reward + 35

    # continue at -5V for delay steps
    for i in range(delay):
        env.step([-1])

    # measure how long until it crosses the threshold again
    steps = 0
    prev_reward = 0
    while prev_reward >= -1e-9:
        steps += 1
        _, reward, _, _, _ = env.step([0])
        prev_reward = reward

    return conv_i, steps


if __name__ == '__main__':
    env, _ = make_train_env(seed=0, reward_fn='my_bbpow_th')
    env.reset(seed=0)

    n_tests = 10
    n_delays = 5

    results = np.zeros((n_tests, n_delays))
    for i in range(n_tests):
        for j, delay in enumerate([0, 30, 120, 500, 2000]):
            conv_i, steps = converge_and_measure(env, delay=delay)
            results[i, j] = steps
            print(f'test={i}, delay={delay}, conv_i={conv_i}, steps={steps}')
            env.reset()

    print(f'mean: {results.mean(axis=0)}, std: {results.std(axis=0)}')
