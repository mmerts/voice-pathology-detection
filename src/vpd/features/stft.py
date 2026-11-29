"""Short-time analysis: pre-emphasis, framing, windowing and STFT (lecture L6).

Implement every function with NumPy only (no librosa, no scipy.signal.stft).
Check your work with:  pytest tests/test_stft.py
"""
import numpy as np


def pre_emphasis(x: np.ndarray, alpha: float = 0.97) -> np.ndarray:
    """Return y[n] = x[n] - alpha * x[n-1] for n >= 1, and y[0] = x[0]."""
    x = np.asarray(x, dtype=float)
    return np.concatenate(([x[0]], x[1:] - alpha * x[:-1]))


def hamming(N: int) -> np.ndarray:
    """Symmetric Hamming window: w[n] = 0.54 - 0.46 cos(2*pi*n / (N-1)), n = 0..N-1."""
    if N == 1:
        return np.ones(1)
    n = np.arange(N)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))


def frame_signal(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    """Split x into overlapping frames, shape (n_frames, frame_len).

    n_frames = 1 + (len(x) - frame_len) // hop  (no padding; leftover samples are dropped).
    Frame i starts at sample i * hop.
    """
    x = np.asarray(x)
    if len(x) < frame_len:
        raise ValueError("signal is shorter than one frame")
    n_frames = 1 + (len(x) - frame_len) // hop
    # Row i holds the indices i*hop .. i*hop + frame_len - 1.
    idx = np.arange(n_frames)[:, None] * hop + np.arange(frame_len)[None, :]
    return x[idx]


def stft(x: np.ndarray, fs: int, frame_ms: float = 25.0, hop_ms: float = 10.0,
         n_fft: int = 512) -> np.ndarray:
    """Complex STFT, shape (n_frames, n_fft // 2 + 1).

    frame_len = round(frame_ms * fs / 1000), hop = round(hop_ms * fs / 1000).
    Each frame is multiplied by hamming(frame_len), zero-padded to n_fft samples and
    transformed with the FFT; only the non-negative frequencies (bins 0..n_fft/2) are kept.
    """
    frame_len = round(frame_ms * fs / 1000)
    hop = round(hop_ms * fs / 1000)
    if frame_len > n_fft:
        raise ValueError("frame_len is longer than n_fft")
    frames = frame_signal(x, frame_len, hop) * hamming(frame_len)
    return np.fft.rfft(frames, n=n_fft, axis=1)


def power_spectrum(X: np.ndarray, n_fft: int) -> np.ndarray:
    """Periodogram |X|^2 / n_fft (same shape as X, real-valued)."""
    return np.abs(X) ** 2 / n_fft
