import time
import logging
logger = logging.getLogger(__name__)

import matplotlib.pyplot as plt

from DBS_Gym_handler import create_DBS_env


SEED = 0
ENV = "env0"
LOG_FILE = "logs/basic_example.log"
N_STEPS = 1000

def main():
    # Set up logging
    logging.basicConfig(filename=LOG_FILE,
                        level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    # Create environment
    env = create_DBS_env(env=ENV, seed=SEED)
    s, _ = env.reset(seed=SEED)

    # Set up live plot of the observation window (shape [1, observe_wind_idxs])
    plt.ion()
    fig, ax = plt.subplots()
    line, = ax.plot(s[0])
    ax.set_ylim(env.observation_space.low.min(), env.observation_space.high.max())
    ax.set_xlabel("Sample in observation window: state")
    ax.set_ylabel("LFP")

    for step in range(N_STEPS):
        if not plt.fignum_exists(fig.number):  # stop when the window is closed
            break

        s2, r, done, truncated, info = env.step(env.action_space.sample())

        line.set_ydata(s2[0])
        ax.set_title(f"Step {step}  |  reward {r:.3f}")
        fig.canvas.draw_idle()
        plt.pause(0.001)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
