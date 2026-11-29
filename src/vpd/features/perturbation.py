"""Source features: F0 by autocorrelation, jitter and shimmer (lecture L8).

NumPy, plus a SciPy Butterworth filter in glottal_cycles. Check with:
pytest tests/test_perturbation.py

Difference from the proposal: periods are measured on the signal low-passed at 2 * F0,
because peak picking on the raw waveform gave about three times Praat's local jitter on SVD.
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


def _cycle_peaks(x: np.ndarray, T0: int) -> tuple[np.ndarray, np.ndarray]:
    """One peak per cycle, refined between samples with a parabola. Returns (times in
    samples, heights)."""
    peaks = [int(np.argmax(x[:T0]))]
    while True:
        # the next peak is searched in a window around one period after the last one
        lo, hi = peaks[-1] + int(0.7 * T0), peaks[-1] + int(1.3 * T0) + 1
        if hi > len(x):
            break
        peaks.append(lo + int(np.argmax(x[lo:hi])))
    # Without the parabola, periods are rounded to whole samples.
    peaks = np.array([p for p in peaks if 0 < p < len(x) - 1])
    y0, y1, y2 = x[peaks - 1], x[peaks], x[peaks + 1]
    denom = y0 - 2 * y1 + y2
    safe = np.where(denom == 0, 1.0, denom)
    shift = np.where(denom == 0, 0.0, 0.5 * (y0 - y2) / safe)
    return peaks + shift, y1 - 0.25 * (y0 - y2) * shift


def glottal_cycles(x: np.ndarray, fs: int, f0: float) -> tuple[np.ndarray, np.ndarray]:
    """Period lengths T_i (s) and peak amplitudes A_i of consecutive glottal cycles
    (len(A) == len(T) + 1).

    Periods come from the peaks of x low-pass filtered at 2 * f0 (zero phase), so that formant
    ripple cannot make the search jump between two peaks of the same cycle; on SVD this brings
    local jitter in line with Praat. Amplitudes are the peaks of the unfiltered signal.
    """
    from scipy.signal import butter, sosfiltfilt

    x = np.asarray(x, dtype=float)
    T0 = int(round(fs / f0))
    if T0 < 2 or len(x) < 2 * T0:
        return np.array([]), np.array([])
    smooth = x
    if 2 * f0 < fs / 2:
        smooth = sosfiltfilt(butter(4, 2 * f0, fs=fs, output="sos"), x)
    times, _ = _cycle_peaks(smooth, T0)
    # The zero-phase filter rings at the ends of the signal: drop cycles within one period of them.
    times = times[(times >= T0) & (times <= len(x) - 1 - T0)]
    if len(times) < 2:
        return np.array([]), np.array([])
    # Amplitude of each cycle: the largest raw sample within a quarter period of its peak time.
    half = max(1, T0 // 4)
    heights = np.array([x[max(0, int(t) - half): int(t) + half + 1].max() for t in times])
    return np.diff(times) / fs, heights
