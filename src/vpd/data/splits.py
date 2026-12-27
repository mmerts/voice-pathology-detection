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


def age_sex_matched(ages: np.ndarray, sexes: np.ndarray, y: np.ndarray, bin_years: int = 5,
                    seed: int = 0, extra=None) -> np.ndarray:
    """Indices of an age- and sex-matched subset (protocol P6).

    In SVD the healthy speakers are much younger (median 22 against 52 years), so age and sex
    alone separate the classes. Within every (sex, age bin) cell, the same number of healthy
    and pathological recordings is drawn at random, so age and sex carry no class information.
    ``extra`` (optional, one value per recording, e.g. the recording period) adds a third key
    to the cells, so that variable carries no class information either.
    """
    rng = np.random.default_rng(seed)
    keep = []
    cells = {}
    extra = [None] * len(y) if extra is None else list(extra)
    for i, key in enumerate(zip(sexes, np.asarray(ages) // bin_years, extra)):
        cells.setdefault(key, {0: [], 1: []})[int(y[i])].append(i)
    for cell in cells.values():
        n = min(len(cell[0]), len(cell[1]))
        for c in (0, 1):
            keep.extend(rng.choice(cell[c], n, replace=False))
    return np.array(sorted(keep), dtype=int)
