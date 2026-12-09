import pytest

import quadrants as qd

from tests import test_utils


@test_utils.test(require=qd.extension.adstack)
def test_ad_break_range_for():
    n = 10
    x = qd.field(qd.f32, shape=n)
    y = qd.field(qd.f32, shape=())

    qd.root.lazy_grad()

    @qd.kernel
    def func():
        for i in range(n):
            if i >= 4:
                break
            y[None] += x[i]

    for i in range(n):
        x[i] = float(i)
    y.grad[None] = 1.0

    func()
    func.grad()

    for i in range(n):
        expected = 1.0 if i < 4 else 0.0
        assert x.grad[i] == pytest.approx(expected)


@test_utils.test(require=qd.extension.adstack)
def test_ad_break_then_continue():
    n = 10
    x = qd.field(qd.f32, shape=n)
    y = qd.field(qd.f32, shape=())

    qd.root.lazy_grad()

    @qd.kernel
    def func():
        for i in range(n):
            if i >= 6:
                break
            if i % 2 == 0:
                continue
            y[None] += x[i]

    for i in range(n):
        x[i] = float(i)
    y.grad[None] = 1.0

    func()
    func.grad()

    for i in range(n):
        expected = 1.0 if (i < 6 and i % 2 == 1) else 0.0
        assert x.grad[i] == pytest.approx(expected)


@test_utils.test(require=qd.extension.adstack)
def test_ad_break_loop_var_after():
    n = 10
    x = qd.field(qd.f32, shape=())
    y = qd.field(qd.f32, shape=())

    qd.root.lazy_grad()

    @qd.kernel
    def func():
        for i in range(n):
            if i >= 3:
                break
            y[None] += x[None]
        # i is available after the loop and equals the break value.
        y[None] += qd.cast(i, qd.f32) * x[None]

    x[None] = 1.0
    y.grad[None] = 1.0

    func()
    func.grad()

    # Forward: y = 3 * x + 3 * x = 6 * x
    assert x.grad[None] == pytest.approx(6.0)
