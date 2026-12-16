"""Rời rạc hóa observation liên tục thành state index."""
from dataclasses import dataclass
import numpy as np


@dataclass
class StateDiscretizer:
    low: list
    high: list
    bins: list

    def __post_init__(self):
        self.low = np.asarray(self.low, dtype=float)
        self.high = np.asarray(self.high, dtype=float)
        self.bins = np.asarray(self.bins, dtype=int)
        if not (len(self.low) == len(self.high) == len(self.bins)):
            raise ValueError("low, high và bins phải có cùng số chiều.")
        if np.any(self.bins < 1) or np.any(self.high <= self.low):
            raise ValueError("bins phải dương và high phải lớn hơn low.")
        self.n_states = int(np.prod(self.bins))

    def encode(self, observation):
        values = np.asarray(observation, dtype=float)
        if values.shape != self.low.shape:
            raise ValueError(f"Observation cần shape {self.low.shape}, nhận {values.shape}.")
        clipped = np.clip(values, self.low, self.high)
        ratios = (clipped - self.low) / (self.high - self.low)
        indices = np.floor(ratios * self.bins).astype(int)
        indices = np.minimum(indices, self.bins - 1)
        return int(np.ravel_multi_index(tuple(indices), tuple(self.bins)))

    def decode(self, state_index):
        indices = np.unravel_index(int(state_index), tuple(self.bins))
        centers = self.low + (np.asarray(indices) + 0.5) * (
            (self.high - self.low) / self.bins
        )
        return centers.tolist()

    def to_dict(self):
        return {
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "bins": self.bins.tolist(),
            "n_states": self.n_states,
        }


def make_discretizer(env_key, bins=None):
    if env_key == "cartpole":
        # Các khoảng được giới hạn thực nghiệm; observation ngoài khoảng sẽ bị clip.
        default_bins = [6, 6, 6, 6]
        low = [-2.4, -3.0, -0.2095, -3.0]
        high = [2.4, 3.0, 0.2095, 3.0]
    elif env_key == "mountaincar":
        default_bins = [20, 20]
        low = [-1.2, -0.07]
        high = [0.6, 0.07]
    else:
        raise ValueError("env_key phải là 'cartpole' hoặc 'mountaincar'.")
    return StateDiscretizer(low, high, bins or default_bins)
