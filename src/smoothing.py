import numpy as np
from collections import deque

class EmotionSmoother:
    def __init__(self, window_size=10):
        """
        window_size = number of past frames to average
        """
        self.buffer = deque(maxlen=window_size)

    def update(self, probs):
        """
        probs: numpy array of softmax probabilities
        """
        self.buffer.append(probs)
        avg_probs = np.mean(self.buffer, axis=0)
        smoothed_label = np.argmax(avg_probs)
        return smoothed_label, avg_probs