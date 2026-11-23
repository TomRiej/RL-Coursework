import logging
logger = logging.getLogger(__name__)

from stable_baselines3 import SAC
from Utils.DBS_Gym_handler import create_DBS_env, get_params_dict

SEED = 10
ENV = "env0"
N_STEPS = 200

LOG_FILE = "logs/reproduction.log"
TB_LOG = "logs/tb_logs/"
MODEL_PATH = "models/"


def train_model(env, model_path):
    model = SAC("MlpPolicy", env, seed=SEED, verbose=1, tensorboard_log=TB_LOG)
    model.learn(total_timesteps=N_STEPS)
    model.save(model_path)

def evaluate_model(env, model_path):
    pass

def main():
    # Set up logging
    logging.basicConfig(filename=LOG_FILE,
                        level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    # Create the environment
    env = create_DBS_env(ENV, SEED)
    print(get_params_dict())
    # train_model(env, MODEL_PATH + ENV + "_seed" + str(SEED) + "_" + str(N_STEPS) + "steps")
    # evaluate_model(env, MODEL_PATH + ENV + "_seed" + str(SEED) + "_" + str(N_STEPS) + "steps")

    env.close()

if __name__ == "__main__":
    main()
