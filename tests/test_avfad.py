import numpy as np

from vpd.data.avfad import segment, voiced_runs


def _three_reps(fs=8000):
    rng = np.random.default_rng(0)
    t = lambda s: np.arange(int(s * fs)) / fs  # noqa: E731
    sil = lambda s: 1e-4 * rng.standard_normal(int(s * fs))  # noqa: E731
    tone = lambda s, f: 0.3 * np.sin(2 * np.pi * f * t(s))  # noqa: E731
    parts = [sil(0.5), tone(2.0, 150), sil(1.0), tone(3.0, 200), sil(1.0), tone(2.0, 250), sil(0.5)]
    return np.concatenate(parts), fs


def test_finds_three_runs_and_takes_the_longest():
    x, fs = _three_reps()
    runs = voiced_runs(x, fs)
    assert len(runs) == 3
    seg, n = segment(x, fs)
    assert n == 3
    assert abs(len(seg) / fs - (3.0 - 0.4)) < 0.05          # middle (longest) tone, 0.2 s trimmed per end
    f = np.argmax(np.abs(np.fft.rfft(seg))) * fs / len(seg)
    assert abs(f - 200) < 2


def test_short_pause_is_bridged_and_short_burst_dropped():
    fs = 8000
    tone = 0.3 * np.sin(2 * np.pi * 200 * np.arange(fs) / fs)
    x = np.concatenate([tone, np.zeros(int(0.1 * fs)), tone,      # 0.1 s pause: bridged
                        np.zeros(fs), tone[:int(0.2 * fs)]])       # 0.2 s burst: dropped
    runs = voiced_runs(x, fs)
    assert len(runs) == 1
    assert abs((runs[0][1] - runs[0][0]) / fs - 2.1) < 0.05
