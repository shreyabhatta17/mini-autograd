import math
import pytest
from nanograd.engine import Value


def numerical_grad(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)


def check(f_value, f_float, x0):
    """f_value works on Value, f_float works on plain floats."""
    x = Value(x0)
    y = f_value(x)
    y.backward()
    expected = numerical_grad(f_float, x0)
    assert x.grad == pytest.approx(expected, rel=1e-4, abs=1e-6)


def test_square_plus_x():
    check(lambda x: x * x + x, lambda x: x * x + x, 3.0)


def test_polynomial():
    check(lambda x: (x * 3 + 1) ** 2 / 4,
          lambda x: (3 * x + 1) ** 2 / 4, -2.0)


def test_tanh():
    check(lambda x: (x * 2).tanh(),
          lambda x: math.tanh(2 * x), 0.5)


def test_relu_positive():
    check(lambda x: (x * x - 1).relu(),
          lambda x: max(0.0, x * x - 1), 2.0)


def test_relu_negative():
    check(lambda x: (x * x - 1).relu(),
          lambda x: max(0.0, x * x - 1), 0.5)


def test_division_and_subtraction():
    check(lambda x: (1 - x) / (x * x + 2),
          lambda x: (1 - x) / (x * x + 2), 1.5)


def test_value_used_twice():
    x = Value(3.0)
    y = x * x + x
    y.backward()
    assert x.grad == 7.0