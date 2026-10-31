import time
import logging
logger = logging.getLogger(__name__)

from DBS_Gym_handler import create_DBS_env


SEED = 0
ENV = "env0"
LOG_FILE = "logs/basic_example.log"

def main():
    # Set up logging
    logging.basicConfig(filename=LOG_FILE,
                        level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    # Create environment
    env = create_DBS_env(env=ENV, seed=SEED)

    # TODO: plot and experiment

if __name__ == "__main__":
    main()
