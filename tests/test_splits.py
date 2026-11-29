import numpy as np

from vpd.data.splits import speaker_folds


def test_speaker_folds_are_speaker_independent():
    rng = np.random.default_rng(0)
    speakers = rng.integers(0, 40, size=200)
    y = (speakers % 3 == 0).astype(int)        # label is a speaker property
    folds = speaker_folds(y, speakers, n_splits=5, seed=0)
    assert len(folds) == 5
    tested = []
    for tr, te in folds:
        assert set(speakers[tr]).isdisjoint(speakers[te])
        assert len(set(y[te])) == 2             # both classes in every test fold
        tested.extend(te.tolist())
    assert sorted(tested) == list(range(len(y)))  # every recording tested exactly once


def test_age_sex_matched_is_balanced_per_cell():
    from vpd.data.splits import age_sex_matched
    rng = np.random.default_rng(0)
    ages = rng.integers(18, 80, 500)
    sexes = rng.choice(["m", "w"], 500)
    y = (ages > 45).astype(int)                  # label strongly tied to age
    keep = age_sex_matched(ages, sexes, y, bin_years=5)
    for s in ("m", "w"):
        for b in set(ages // 5):
            cell = keep[(sexes[keep] == s) & (ages[keep] // 5 == b)]
            assert (y[cell] == 0).sum() == (y[cell] == 1).sum()
