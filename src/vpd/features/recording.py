"""One recording -> model inputs: a log-mel spectrogram for the CNN and one handcrafted
feature vector for the MLP (Sec. IV of the proposal).

The handcrafted vector has two named groups, used by the ablations (protocol P4):
  envelope  MFCC and delta statistics, formant frequencies and bandwidths
  source    F0, jitter, shimmer and the LPC-residual statistics
"""
import numpy as np

from .. import config
from .lpc import formants, lpc, lpc_residual
from .mfcc import deltas, dct_ii, log_mel_spectrogram, mel_filterbank
from .perturbation import f0_autocorr, glottal_cycles, jitter_local, shimmer_local
from .stft import frame_signal, power_spectrum, pre_emphasis, stft


def log_mel(x: np.ndarray, fs: int = config.FS) -> np.ndarray:
    """Log-mel spectrogram, shape (n_mels, n_frames)."""
    P = power_spectrum(stft(pre_emphasis(x, config.PRE_EMPHASIS), fs, config.FRAME_MS,
                            config.HOP_MS, config.N_FFT), config.N_FFT)
    return log_mel_spectrogram(P, mel_filterbank(config.N_MELS, config.N_FFT, fs)).T


def _stats(M: np.ndarray) -> np.ndarray:
    """Mean and standard deviation over frames (rows), ignoring NaN."""
    if M.size == 0 or np.all(np.isnan(M)):
        return np.zeros(2 * (M.shape[1] if M.ndim == 2 else 1))
    return np.concatenate([np.nanmean(M, axis=0), np.nanstd(M, axis=0)])


def _kurtosis(e: np.ndarray) -> float:
    e = e - e.mean()
    v = np.mean(e ** 2)
    return float(np.mean(e ** 4) / v ** 2) if v > 0 else 0.0


ENVELOPE, SOURCE = "envelope", "source"


def handcrafted(x: np.ndarray, fs: int = config.FS,
                lpc_order: int = config.LPC_ORDER) -> dict[str, np.ndarray]:
    """Return {"envelope": vector, "source": vector} for one recording.

    Use a lower lpc_order at 8 kHz (fs/1000 + 2, i.e. 10), as in the cross-database test P2.
    """
    frame_len = round(config.FRAME_MS * fs / 1000)
    hop = round(config.HOP_MS * fs / 1000)

    # Envelope: MFCC + deltas (frame statistics), formants of each frame.
    L = log_mel(x, fs).T
    C = dct_ii(L, config.N_MFCC)
    frames = frame_signal(pre_emphasis(x, config.PRE_EMPHASIS), frame_len, hop)
    energy = np.sum(frames ** 2, axis=1)
    voiced = energy > 0.01 * energy.max()            # skip near-silent frames for LPC
    F, B, res_energy, kurt = [], [], [], []
    for fr in frames[voiced]:
        a, err = lpc(fr, lpc_order)
        f, b = formants(a, fs, n=3)
        F.append(f)
        B.append(b)
        r0 = np.sum(fr ** 2)
        res_energy.append(err / r0 if r0 > 0 else 0.0)
        kurt.append(_kurtosis(lpc_residual(fr, a)))
    envelope = np.concatenate([_stats(C), _stats(deltas(C, config.DELTA_N)),
                               _stats(np.array(F)), _stats(np.array(B))])

    # Source: F0 track, jitter, shimmer, LPC residual.
    f0s = np.array([f0_autocorr(fr, fs, config.F0_MIN, config.F0_MAX)
                    for fr in frame_signal(x, 2 * frame_len, hop)])
    v = f0s[f0s > 0]
    jit = shim = 0.0
    if len(v) >= 3:
        T, A = glottal_cycles(x, fs, float(np.median(v)))
        if len(T) >= 3:
            jit, shim = jitter_local(T), shimmer_local(A)
    source = np.array([
        np.median(v) if len(v) else 0.0,
        np.std(v) / np.median(v) if len(v) > 1 else 0.0,   # relative F0 variation
        len(v) / max(len(f0s), 1),                          # voiced fraction
        jit, shim,
        *_stats(np.array(res_energy)[:, None]),
        *_stats(np.array(kurt)[:, None]),
    ])
    return {ENVELOPE: np.nan_to_num(envelope), SOURCE: np.nan_to_num(source)}
