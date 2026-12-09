import numpy as np

import quadrants as qd
from tests import test_utils


@test_utils.test(kernel_fusion=True)
def test_kernel_fusion_elementwise_parity():
    # Two adjacent same-bound loops with a same-index producer/consumer
    # dependency: the fusion pass should merge them; results must match the
    # unfused reference exactly.
    n = 128
    x = qd.field(qd.f32, n)
    y = qd.field(qd.f32, n)
    z = qd.field(qd.f32, n)

    @qd.kernel
    def compute():
        for i in range(n):
            y[i] = x[i] * 2.0
        for i in range(n):
            z[i] = y[i] + 1.0

    xs = np.random.rand(n).astype(np.float32)
    x.from_numpy(xs)
    compute()

    np.testing.assert_allclose(y.to_numpy(), xs * 2.0, rtol=0, atol=0)
    np.testing.assert_allclose(z.to_numpy(), xs * 2.0 + 1.0, rtol=0, atol=0)


@test_utils.test(kernel_fusion=True)
def test_kernel_fusion_stencil_not_fused_but_correct():
    # The second loop reads y[i + 1] (a cross-iteration dependency): the pass
    # must refuse to fuse, and the result must stay correct either way.
    n = 64
    x = qd.field(qd.f32, n)
    y = qd.field(qd.f32, n)
    z = qd.field(qd.f32, n)

    @qd.kernel
    def compute():
        for i in range(n):
            y[i] = x[i] * 2.0
        for i in range(n - 1):
            z[i] = y[i + 1]

    xs = np.random.rand(n).astype(np.float32)
    x.from_numpy(xs)
    compute()

    np.testing.assert_allclose(z.to_numpy()[:-1], xs[1:] * 2.0, rtol=0, atol=0)


@test_utils.test(kernel_fusion=True)
def test_kernel_fusion_distinct_fields_parity():
    # No cross-loop dependency at all: always safe to fuse; check numerics.
    n = 256
    x = qd.field(qd.f32, n)
    y = qd.field(qd.f32, n)

    @qd.kernel
    def compute():
        for i in range(n):
            x[i] = qd.cast(i, qd.f32) + 1.0
        for i in range(n):
            y[i] = qd.cast(i, qd.f32) * 3.0

    compute()
    np.testing.assert_allclose(x.to_numpy(), np.arange(n, dtype=np.float32) + 1.0, rtol=0, atol=0)
    np.testing.assert_allclose(y.to_numpy(), np.arange(n, dtype=np.float32) * 3.0, rtol=0, atol=0)


@test_utils.test(kernel_fusion=True)
def test_kernel_fusion_serial_and_loop_mix():
    # Serial tasks adjacent to a pair of fusable range_fors: order and
    # results must be preserved regardless of what gets fused.
    n = 32
    x = qd.field(qd.f32, n)
    y = qd.field(qd.f32, n)

    @qd.kernel
    def compute():
        x[0] = 5.0
        for i in range(n):
            y[i] = x[i] * 2.0
        for i in range(1, n):
            x[i] = y[i - 1]

    compute()
    ys = y.to_numpy()
    xs = x.to_numpy()
    assert xs[0] == 5.0
    assert ys[0] == 10.0
    for i in range(1, n):
        assert xs[i] == ys[i - 1]
