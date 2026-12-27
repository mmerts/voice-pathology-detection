import numpy as np

from vpd.data import pvqd


def test_norm_id_matches_table_and_file_names():
    assert pvqd.norm_id("BL01 ENSS.wav") == pvqd.norm_id("BL01") == "bl01"
    assert pvqd.norm_id("LA1001ENSS.wav") == "la1001"
    assert pvqd.norm_id("PT12_E_NSS.wav") == pvqd.norm_id("PT12_eNSS.wav") == "pt12"


def test_label_rule():
    assert pvqd.label_of("N") == 0 and pvqd.label_of(" n ") == 0
    assert pvqd.label_of("Y") == 1 and pvqd.label_of("MTD") == 1
    assert pvqd.label_of("") is None


def _vowel(formants, fs=8000, dur=2.0, f0=120):
    t = np.arange(int(dur * fs)) / fs
    return sum(a * np.sin(2 * np.pi * f * t) for f, a in formants) * (1 + 0.1 * np.sin(2 * np.pi * f0 * t))


def test_a_is_chosen_over_i_and_silence():
    fs = 8000
    a = _vowel([(700, 1.0), (1200, 0.5)])          # /a/: energy below 1.3 kHz
    i = _vowel([(300, 1.0), (2300, 0.8)])          # /i/: strong energy above 1.8 kHz
    gap = np.zeros(fs // 2)
    y = np.r_[gap, i, gap, a, gap] * 0.3 + 1e-4 * np.random.default_rng(0).standard_normal(len(gap) * 3 + len(a) + len(i))
    seg, k = pvqd.segment(y, fs)
    assert k == 1 and seg is not None
    assert pvqd.high_ratio_db(seg, fs) < pvqd.A_MAX_HIGH_RATIO_DB
    assert not pvqd.is_a(i * 0.3, fs)
