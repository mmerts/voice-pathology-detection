import numpy as np

from vpd.data.splits import age_sex_matched
from vpd.data.svd import clean_positions, exclusion_flags, year_period


def rec(sid, spk, date="1999-01-01", age=40, diagnosis="healthy", note="", label=None):
    return {"session_id": sid, "speaker_id": spk, "date": date, "age": age, "diagnosis": diagnosis,
            "note": note, "label": 0 if diagnosis == "healthy" else 1 if label is None else label}


def test_each_rule_excludes():
    assert exclusion_flags(rec(1, 1, age=17))["minor"]
    assert exclusion_flags(rec(2, 2, diagnosis="Laryngitis; Sängerstimme"))["singer"]
    assert exclusion_flags(rec(3, 3, diagnosis="Balbuties"))["non_voice"]
    assert exclusion_flags(rec(4, 4, diagnosis="Chordektomie"))["post_surgery"]
    assert exclusion_flags(rec(5, 5, diagnosis="Rekurrensparese", note="Erste Aufnahme nach Botox"))["post_treatment_note"]
    assert exclusion_flags(rec(139, 6))["bad_file"]
    assert not any(exclusion_flags(rec(7, 7, diagnosis="Laryngitis", note="Kontrolle")).values())


def test_thyroid_surgery_is_a_cause_not_a_treatment():
    r = rec(8, 8, diagnosis="Rekurrensparese", note="Zustand nach Strumektomie")
    assert not exclusion_flags(r)["post_treatment_note"]


def test_one_earliest_eligible_session_per_speaker():
    index = [rec(10, 1, date="2001-05-01"), rec(11, 1, date="1999-03-01"),
             rec(12, 2, date="1998-01-01", age=16), rec(13, 2, date="2000-01-01"),
             rec(14, 3, diagnosis="Chordektomie")]
    keep = clean_positions(index)
    assert [index[i]["session_id"] for i in keep] == [11, 13]   # speaker 3 has nothing eligible


def test_year_period():
    assert [year_period(d) for d in ("1997-06-01", "1998-12-31", "1999-01-01", "2000-12-31",
                                     "2001-01-01")] == [0, 0, 1, 1, 2]


def test_matching_with_extra_key_balances_every_cell():
    rng = np.random.default_rng(1)
    n = 600
    ages, sexes = rng.integers(18, 80, n), rng.choice(["m", "w"], n)
    period = rng.integers(0, 3, n)
    y = ((period == 2) | (rng.random(n) < 0.3)).astype(int)     # label tied to the period
    keep = age_sex_matched(ages, sexes, y, seed=0, extra=period)
    cells = {}
    for i in keep:
        cells.setdefault((sexes[i], ages[i] // 5, period[i]), []).append(y[i])
    assert all(sum(v) * 2 == len(v) for v in cells.values())


def test_extra_none_gives_the_old_subset():
    rng = np.random.default_rng(2)
    ages, sexes, y = rng.integers(18, 80, 300), rng.choice(["m", "w"], 300), rng.integers(0, 2, 300)
    assert np.array_equal(age_sex_matched(ages, sexes, y, seed=3),
                          age_sex_matched(ages, sexes, y, seed=3, extra=None))
