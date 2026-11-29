"""Linear prediction: autocorrelation method, Levinson-Durbin, residual, formants (lecture L7).

Convention used everywhere in this project (the same as in the proposal):
    prediction        s_hat[n] = sum_{k=1..p} a_k * s[n-k]
    residual          e[n]     = s[n] - sum_{k=1..p} a_k * s[n-k]
    inverse filter    A(z)     = 1 - sum_{k=1..p} a_k * z^{-k}

NumPy only (scipy.signal.lfilter is allowed for the residual). Check with:  pytest tests/test_lpc.py
"""
import numpy as np

from .stft import hamming


def autocorr(x: np.ndarray, p: int) -> np.ndarray:
    """Biased autocorrelation r[k] = sum_n x[n] * x[n+k], for k = 0..p (length p+1)."""
    x = np.asarray(x, dtype=float)
    N = len(x)
    return np.array([x[: N - k] @ x[k:] if k < N else 0.0 for k in range(p + 1)])


def levinson_durbin(r: np.ndarray, p: int) -> tuple[np.ndarray, float]:
    """Solve the normal equations sum_k a_k r[|i-k|] = r[i] (i = 1..p) with Levinson-Durbin.

    Returns (a, err): a = [a_1, ..., a_p] and the final prediction error
    err = r[0] - sum_k a_k r[k].
    """
    a = np.zeros(p)
    err = float(r[0])
    if err <= 0:                            # silent frame: no prediction possible
        return a, 0.0
    for i in range(1, p + 1):
        # reflection coefficient k_i = (r[i] - sum_{j<i} a_j r[i-j]) / E_{i-1}
        k = (r[i] - a[: i - 1] @ r[i - 1:0:-1]) / err
        prev = a[: i - 1].copy()
        a[: i - 1] = prev - k * prev[::-1]  # a_j^(i) = a_j^(i-1) - k_i a_{i-j}^(i-1)
        a[i - 1] = k
        err *= 1.0 - k * k
    return a, err


def lpc(frame: np.ndarray, p: int) -> tuple[np.ndarray, float]:
    """LPC of one frame with the autocorrelation method: window with hamming(len(frame)),
    compute autocorr up to lag p, then levinson_durbin."""
    frame = np.asarray(frame, dtype=float)
    return levinson_durbin(autocorr(frame * hamming(len(frame)), p), p)


def lpc_residual(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Inverse-filter x with A(z): e[n] = x[n] - sum_k a_k x[n-k] (zero initial conditions)."""
    from scipy.signal import lfilter
    return lfilter(np.concatenate(([1.0], -np.asarray(a, dtype=float))), [1.0], x)


def formants(a: np.ndarray, fs: int, n: int = 3, fmin: float = 90.0,
             bmax: float = 400.0) -> tuple[np.ndarray, np.ndarray]:
    """Formant frequencies and bandwidths (Hz) from the roots of A(z).

    For each root z with Im(z) > 0:   F = angle(z) * fs / (2*pi),   B = -(fs/pi) * ln|z|.
    Keep roots with F > fmin and B < bmax, sort by F, return the first n.
    If fewer than n remain, pad with np.nan. Returns (F, B), each of length n.
    """
    roots = np.roots(np.concatenate(([1.0], -np.asarray(a, dtype=float))))
    roots = roots[np.imag(roots) > 0]
    F = np.angle(roots) * fs / (2 * np.pi)
    B = -(fs / np.pi) * np.log(np.abs(roots))
    keep = (F > fmin) & (B < bmax)
    order = np.argsort(F[keep])
    F, B = F[keep][order][:n], B[keep][order][:n]
    pad = n - len(F)
    return np.pad(F, (0, pad), constant_values=np.nan), np.pad(B, (0, pad), constant_values=np.nan)
