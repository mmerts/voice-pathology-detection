"""Source features: F0 by autocorrelation, jitter and shimmer (lecture L8).

NumPy only. Check with:  pytest tests/test_perturbation.py
"""
import numpy as np


def f0_autocorr(frame: np.ndarray, fs: int, fmin: float = 60.0, fmax: float = 400.0,
                voicing_threshold: float = 0.3) -> float:
    """F0 (Hz) of one frame, or 0.0 if the frame is judged unvoiced.

    1. Normalized biased autocorrelation rho[k] = r[k] / r[0], with r[k] = sum_n x[n] x[n+k]
       (no windowing).
    2. Search lags k from ceil(fs / fmax) to floor(fs / fmin) (inclusive) and take the
       lag k* with the largest rho.
    3. If rho[k*] < voicing_threshold return 0.0, else return fs / k*.
    """
    x = np.asarray(frame, dtype=float)
    N = len(x)
    r0 = x @ x
    if r0 <= 0:
        return 0.0
    k_lo = int(np.ceil(fs / fmax))
    k_hi = min(int(np.floor(fs / fmin)), N - 1)
    if k_lo > k_hi:
        return 0.0
    lags = np.arange(k_lo, k_hi + 1)
    rho = np.array([x[: N - k] @ x[k:] for k in lags]) / r0
    best = int(np.argmax(rho))
    return 0.0 if rho[best] < voicing_threshold else fs / lags[best]


def jitter_local(periods: np.ndarray) -> float:
    """Local jitter: mean |T_i - T_{i+1}| divided by mean T (dimensionless)."""
    T = np.asarray(periods, dtype=float)
    return float(np.mean(np.abs(np.diff(T))) / np.mean(T))


def shimmer_local(amplitudes: np.ndarray) -> float:
    """Local shimmer: mean |A_i - A_{i+1}| divided by mean A (dimensionless)."""
    A = np.asarray(amplitudes, dtype=float)
    return float(np.mean(np.abs(np.diff(A))) / np.mean(A))


def glottal_cycles(x: np.ndarray, fs: int, f0: float) -> tuple[np.ndarray, np.ndarray]:
    """Period lengths T_i (s) and peak amplitudes A_i of consecutive glottal cycles.

    Week-2 task (no test yet): find one peak per cycle, searching for the next peak
    roughly 1/f0 seconds after the previous one. Periods are the differences of
    consecutive peak times; amplitudes are the peak values.
    """
    x = np.asarray(x, dtype=float)
    T0 = int(round(fs / f0))
    if T0 < 2 or len(x) < 2 * T0:
        return np.array([]), np.array([])
    peaks = [int(np.argmax(x[:T0]))]
    while True:
        # the next peak is searched in a window around one period after the last one
        lo, hi = peaks[-1] + int(0.7 * T0), peaks[-1] + int(1.3 * T0) + 1
        if hi > len(x):
            break
        peaks.append(lo + int(np.argmax(x[lo:hi])))
    peaks = np.array(peaks)
    return np.diff(peaks) / fs, x[peaks]
