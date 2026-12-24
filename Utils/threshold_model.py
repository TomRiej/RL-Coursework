import numpy as np

class ThresholdModel:
    """Model action = −2.5 V if L > θ else 0."""
    def __init__(self, model, threshold=-2):
        self.model = model
        self.threshold = threshold
        self.action_space = (-1, -0.5, 0, 0.5, 1)
        # self.observations = []
        self.actions = []

    def predict(self, observations, *args, **kwargs):
        # self.observations.append(np.array(observations))   # copy, shape (1, 13)
        recent_level = np.mean(observations)
        action = [-0.5] if recent_level > self.threshold else [0.0]
        self.actions.append(action)
        return [action], {}
