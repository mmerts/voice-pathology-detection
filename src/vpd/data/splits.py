"""Speaker-independent, stratified cross-validation folds (protocol P1)."""
import numpy as np


def speaker_folds(y: np.ndarray, speakers: np.ndarray, n_splits: int = 5,
                  seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a list of (train_idx, test_idx) index arrays.

    Rules: every speaker's recordings fall into exactly one test fold (no speaker in both
    train and test), and each fold keeps roughly the overall healthy/pathological ratio.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in cv.split(np.zeros(len(y)), y, groups=speakers)]


def record_folds(y: np.ndarray, n_splits: int = 5,
                 seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds that ignore the speaker (protocol P5, the "leaky" split).

    A speaker with several recordings can land in both training and test. Used only to
    measure how much this inflates the score compared with speaker_folds.
    """
    from sklearn.model_selection import StratifiedKFold
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in cv.split(np.zeros(len(y)), y)]
