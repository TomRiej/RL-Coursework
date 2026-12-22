import numpy as np

class RecordingModel:
    """Saves every observation passed to predict(); behaviour is unchanged."""
    def __init__(self, model):
        self.model = model
        self.observations = []

    def predict(self, observations, *args, **kwargs):
        self.observations.append(np.array(observations))   # copy, shape (1, 13)
        return self.model.predict(observations, *args, **kwargs)

    def get_observations(self):
        return np.concatenate(self.observations)           # (n_steps, 13)
