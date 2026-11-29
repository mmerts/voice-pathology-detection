import numpy as np

from vpd.features import perturbation as P

FS = 16000


def test_f0_of_sine():
    t = np.arange(int(0.04 * FS)) / FS
    assert abs(P.f0_autocorr(np.sin(2 * np.pi * 150.0 * t), FS) - 150.0) < 2.0


def test_f0_unvoiced_noise_and_silence():
    assert P.f0_autocorr(np.random.default_rng(1).standard_normal(640), FS) == 0.0
    assert P.f0_autocorr(np.zeros(640), FS) == 0.0


def test_jitter_and_shimmer():
    T = np.array([0.010, 0.011, 0.010, 0.011])
    np.testing.assert_allclose(P.jitter_local(T), 0.001 / 0.0105)
    np.testing.assert_allclose(P.jitter_local(np.full(5, 0.008)), 0.0)
    A = np.array([1.0, 0.8, 1.0, 0.8])
    np.testing.assert_allclose(P.shimmer_local(A), 0.2 / 0.9)


def test_glottal_cycles_of_pulse_train():
    # Pulses every 100 samples (160 Hz at 16 kHz) with alternating heights 1.0 / 0.8.
    x = np.zeros(2000)
    x[50::100] = [1.0, 0.8] * 10
    T, A = P.glottal_cycles(x, FS, f0=160.0)
    assert len(A) == len(T) + 1 and len(T) >= 15
    np.testing.assert_allclose(T, 100 / FS, rtol=1e-3)
    assert set(np.round(A, 6)) == {1.0, 0.8}
    np.testing.assert_allclose(P.shimmer_local(A), 0.2 / 0.9)


def test_jitter_of_pure_tone_is_near_zero():
    # 173.3 Hz has a period of 92.3 samples at 16 kHz: peaks fall between samples, and
    # rounding them to whole samples would report about 0.5 % jitter for a perfect tone.
    t = np.arange(FS // 2) / FS
    T, A = P.glottal_cycles(np.sin(2 * np.pi * 173.3 * t), FS, f0=173.3)
    assert P.jitter_local(T) < 0.001
    assert P.shimmer_local(A) < 0.001
