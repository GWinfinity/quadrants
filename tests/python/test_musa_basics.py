"""Smoke tests for the MUSA backend.

These tests are skipped unless Quadrants is built with QD_WITH_MUSA=ON and a
MUSA device is detected at runtime.
"""

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test(arch=qd.musa)
def test_musa_init():
    assert qd.cfg.arch == qd.musa


@test_utils.test(arch=qd.musa)
def test_musa_ndarray_fill():
    a = qd.ndarray(dtype=qd.f32, shape=(64,))

    @qd.kernel
    def fill():
        for i in a:
            a[i] = 1.0

    fill()
    qd.sync()
    np.testing.assert_allclose(a.to_numpy(), np.ones(64, dtype=np.float32))


@test_utils.test(arch=qd.musa)
def test_musa_tensor_arg():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("torch_musa not available")

    a = qd.ndarray(dtype=qd.f32, shape=(64,))
    t = torch.ones(64, dtype=torch.float32, device="musa")

    @qd.kernel
    def copy_from_tensor(src: qd.types.ndarray(ndim=1, dtype=qd.f32)):
        for i in a:
            a[i] = src[i]

    copy_from_tensor(t)
    qd.sync()
    np.testing.assert_allclose(a.to_numpy(), np.ones(64, dtype=np.float32))