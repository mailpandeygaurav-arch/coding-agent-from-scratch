import pytest

from shop.pricing import add_tax, apply_discount, final_price


def test_discount_twenty_percent():
    assert apply_discount(100, 20) == 80


def test_no_discount():
    assert apply_discount(250, 0) == 250


def test_tax():
    assert add_tax(100) == 118.0


def test_final_price():
    assert final_price(100, 50) == 59.0


def test_bad_percent():
    with pytest.raises(ValueError):
        apply_discount(100, 120)
