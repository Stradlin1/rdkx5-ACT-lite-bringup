import numpy as np
import pytest
from x5_act.normalization import AffineNormalizer


def test_inverse_and_chunk_shapes(tmp_path):
    np.save(tmp_path / 'mean.npy', np.array([.2, 0.0], np.float32))
    np.save(tmp_path / 'std.npy', np.array([.1, .5], np.float32))
    norm = AffineNormalizer.from_npy(tmp_path/'mean.npy', tmp_path/'std.npy')
    chunk = np.array([[0.0, 1.0], [1.0, -1.0]], np.float32)
    np.testing.assert_allclose(norm.unnormalize(chunk), [[.2,.5],[.3,-.5]],rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(norm.normalize(norm.unnormalize(chunk)), chunk,rtol=1e-6,atol=1e-6)


def test_reject_zero_std(tmp_path):
    np.save(tmp_path/'mean.npy',np.array([0,0]))
    np.save(tmp_path/'std.npy',np.array([0,1]))
    with pytest.raises(ValueError):
        AffineNormalizer.from_npy(tmp_path/'mean.npy',tmp_path/'std.npy')
