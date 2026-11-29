import numpy as np
import torch

from vpd.features.recording import ENVELOPE, SOURCE, handcrafted, log_mel
from vpd.models.fusion import FeatureMLP, FusionNet, SmallCNN

FS = 16000


def test_fusion_shapes_and_ablation_branches():
    spec, feats = torch.randn(4, 1, 40, 100), torch.randn(4, 20)
    for cnn, mlp in [(SmallCNN(), FeatureMLP(20)), (SmallCNN(), None), (None, FeatureMLP(20))]:
        assert FusionNet(cnn, mlp)(spec, feats).shape == (4,)


def test_recording_features_on_a_vowel_like_signal():
    # 150 Hz pulse train through a 700 Hz resonance: a crude /a/.
    rng = np.random.default_rng(0)
    x = np.zeros(FS)
    x[:: FS // 150] = 1.0
    from scipy.signal import lfilter
    r, th = np.exp(-np.pi * 100 / FS), 2 * np.pi * 700 / FS
    x = lfilter([1.0], [1.0, -2 * r * np.cos(th), r * r], x) + 1e-3 * rng.standard_normal(FS)
    assert log_mel(x).shape == (40, 1 + (FS - 400) // 160)
    h = handcrafted(x)
    assert np.all(np.isfinite(h[ENVELOPE])) and np.all(np.isfinite(h[SOURCE]))
    assert abs(h[SOURCE][0] - 150) < 5            # median F0
    assert h[SOURCE][3] < 0.01                    # jitter of a perfectly periodic signal
