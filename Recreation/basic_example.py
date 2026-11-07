import logging
logger = logging.getLogger(__name__)

import matplotlib.pyplot as plt

from DBS_Gym_handler import create_DBS_env, get_params_dict
from DBS_plotter import DBS_Plotter
from environment.utils import units2sec, calc_beta_band_power


SEED = 0
ENV = "env0"
LOG_FILE = "logs/basic_example.log"
N_STEPS = 200

def main():
    # Create environment
    env = create_DBS_env(env=ENV, seed=SEED)
    s, _ = env.reset(seed=SEED)
    params_dict = get_params_dict(ENV)

    plotter = DBS_Plotter(s, units2sec(params_dict['verbose_dt']))

    pwrs = []
    # action range is [-5, 5] V
    a = [0.0] # [V]

    for i in range(N_STEPS):
        s2, r, _, _, _ = env.step(a)
        plotter.update(s2)

        # power calc not working yet
        pwrs.append(calc_beta_band_power(s2, units2sec(params_dict['verbose_dt']), 12.5, 21))

        if i % 10 == 0:
            print(f"Iteration: {i}, Action: {a}, Reward: {r}")

    logger.info(f"Action: {a} for {N_STEPS} steps: Mean power: {sum(pwrs) / len(pwrs)}")


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(filename=LOG_FILE,
                        level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    main()
