import time
import logging
logger = logging.getLogger(__name__)

from DBS_Gym_handler import create_DBS_env


SEED = 0
ENV = "env0"
LOG_FILE = "logs/DBS_Gym_timer.log"
TIMESTEPS = 10000

def main():
    # Set up logging
    logging.basicConfig(filename=LOG_FILE,
                        level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    # Create environment
    env = create_DBS_env(env=ENV, seed=SEED)

    # Time TIMESTEPS steps
    logger.info(f"Start timer and run {TIMESTEPS} steps...")
    start_time = time.time()
    for i in range(TIMESTEPS):
        # print(f"Step {i}")
        env.step(env.action_space.sample())
    end_time = time.time()

    # Log training time
    logging.info(f"Training time: {end_time - start_time} seconds")

if __name__ == "__main__":
    main()
