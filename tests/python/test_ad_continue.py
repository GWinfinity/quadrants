import pytest

import quadrants as qd

from tests import test_utils


@test_utils.test(require=qd.extension.adstack)
def test_ad_continue_range_for():
    n = 10
    x = qd.field(qd.f32, shape=n)
    y = qd.field(qd.f32, shape=())

    qd.root.lazy_grad()

    @qd.kernel
    def func():
        for i in range(n):
            if i % 2 == 0:
                continue
            y[None] += x[i]

    for i in range(n):
        x[i] = float(i)
    y.grad[None] = 1.0

    func()
    func.grad()

    for i in range(n):
        expected = 1.0 if i % 2 == 1 else 0.0
        assert x.grad[i] == pytest.approx(expected)


@test_utils.test(require=qd.extension.adstack)
def test_ad_continue_atomic_add():
    n = 8
    x = qd.field(qd.f32, shape=n)
    y = qd.field(qd.f32, shape=())

    qd.root.lazy_grad()

    @qd.kernel
    def func():
        for i in range(n):
            if i < 3:
                continue
            qd.atomic_add(y[None], x[i])

    for i in range(n):
        x[i] = float(i)
    y.grad[None] = 1.0

    func()
    func.grad()

    for i in range(n):
        expected = 1.0 if i >= 3 else 0.0
        assert x.grad[i] == pytest.approx(expected)


@test_utils.test(require=qd.extension.adstack)
def test_ad_continue_nested_if():
    n = 8
    x = qd.field(qd.f32, shape=n)
    y = qd.field(qd.f32, shape=n)

    qd.root.lazy_grad()

    @qd.kernel
    def func():
        for i in range(n):
            if i < 4:
                if i % 2 == 0:
                    continue
            y[i] = x[i]

    for i in range(n):
        x[i] = float(i)
        y.grad[i] = 1.0

    func()
    func.grad()

    for i in range(n):
        skipped = (i < 4) and (i % 2 == 0)
        expected = 0.0 if skipped else 1.0
        assert x.grad[i] == pytest.approx(expected)


@test_utils.test(require=qd.extension.adstack)
def test_ad_continue_global_store():
    n = 6
    x = qd.field(qd.f32, shape=n)
    y = qd.field(qd.f32, shape=n)

    qd.root.lazy_grad()

    @qd.kernel
    def func():
        for i in range(n):
            if i == 2:
                continue
            y[i] = x[i] * 2.0

    for i in range(n):
        x[i] = float(i)
        y.grad[i] = 1.0

    func()
    func.grad()

    for i in range(n):
        expected = 0.0 if i == 2 else 2.0
        assert x.grad[i] == pytest.approx(expected)
