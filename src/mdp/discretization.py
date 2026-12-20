
import numpy as np


class StateDiscretizer:
    """
    Chuyen trang thai lien tuc thanh trang thai roi rac.
    """

    def __init__(self, low, high, bins):

        self.low = np.asarray(low, dtype=float)
        self.high = np.asarray(high, dtype=float)

        raw_bins = np.asarray(bins)

        if self.low.ndim != 1 or self.high.ndim != 1:
            raise ValueError("low va high phai la mang 1 chieu")

        if raw_bins.ndim != 1:
            raise ValueError("bins phai la mang 1 chieu")

        if not (
            len(self.low) == len(self.high) == len(raw_bins)
        ):
            raise ValueError("Kich thuoc low, high, bins khong khop")

        if not np.all(np.isfinite(self.low)) or not np.all(
            np.isfinite(self.high)
        ):
            raise ValueError("low va high phai la so huu han")

        if not np.issubdtype(raw_bins.dtype, np.integer):
            raise ValueError("bins phai la so nguyen")

        self.bins = raw_bins.astype(int)

        if np.any(self.high <= self.low):
            raise ValueError("high phai lon hon low")

        if np.any(self.bins <= 0):
            raise ValueError("So bins phai lon hon 0")

        self.edges = [
            np.linspace(
                self.low[i],
                self.high[i],
                self.bins[i] + 1
            )[1:-1]
            for i in range(len(self.bins))
        ]

    def discretize(self, state):
        """
        Chuyen observation thanh tuple cac bin.
        """

        state = np.asarray(state, dtype=float)

        if state.shape != self.low.shape:
            raise ValueError("State khong dung so chieu")

        if not np.all(np.isfinite(state)):
            raise ValueError("State chua NaN hoac Infinity")

        state = np.clip(state, self.low, self.high)

        discrete_state = tuple(
            int(np.digitize(state[i], self.edges[i]))
            for i in range(len(state))
        )

        return discrete_state

    def state_to_id(self, state):
        """
        Chuyen tuple trang thai thanh mot ID duy nhat.
        """

        discrete_state = self.discretize(state)

        return int(
            np.ravel_multi_index(
                discrete_state,
                tuple(self.bins)
            )
        )
