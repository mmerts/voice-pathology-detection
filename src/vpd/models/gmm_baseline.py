"""Baseline: one diagonal-covariance GMM per class on frame-level MFCC + delta (lecture L11)."""
import numpy as np


class GMMBaseline:
    """Two GMMs (healthy, pathological). Score = sum over frames of
    log p(x_t | pathological) - log p(x_t | healthy)."""

    def __init__(self, n_components: int = 16, seed: int = 0):
        self.n_components = n_components
        self.seed = seed

    def fit(self, frames_per_recording: list[np.ndarray], labels: np.ndarray) -> "GMMBaseline":
        from sklearn.mixture import GaussianMixture
        labels = np.asarray(labels)
        self.gmms = {}
        for c in (0, 1):
            X = np.vstack([f for f, y in zip(frames_per_recording, labels) if y == c])
            self.gmms[c] = GaussianMixture(self.n_components, covariance_type="diag",
                                           reg_covar=1e-3, max_iter=200,
                                           random_state=self.seed).fit(X)
        return self

    def score(self, frames: np.ndarray) -> float:
        """Log-likelihood ratio of one recording (> 0 means 'pathological' is more likely).

        Averaged over frames, so long and short recordings are on the same scale.
        """
        return float(np.mean(self.gmms[1].score_samples(frames) - self.gmms[0].score_samples(frames)))
