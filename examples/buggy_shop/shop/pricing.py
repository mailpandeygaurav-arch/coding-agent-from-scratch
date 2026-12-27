"""Pricing rules for the shop."""


def apply_discount(price: float, percent: float) -> float:
    """Price after a percentage discount. percent is a whole number: 20 means 20%."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return price - price * percent


def add_tax(price: float, rate: float = 0.18) -> float:
    """Price including tax (default 18% GST)."""
    return round(price * (1 + rate), 2)


def final_price(price: float, percent: float) -> float:
    """Discount first, then tax."""
    return add_tax(apply_discount(price, percent))
