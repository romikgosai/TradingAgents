"""How a price is written in tool output."""

import math


def price_text(value: float) -> str:
    """A price with six significant digits and at least two decimals.

    Fixed decimals print a sub-cent coin as 0.00 and a currency pair without its
    pips; this keeps both readable.
    """
    if not math.isfinite(value):
        return str(value)
    decimals = 2 if value == 0 else max(2, 5 - math.floor(math.log10(abs(value))))
    whole, _, fraction = f"{value:.{decimals}f}".partition(".")
    return f"{whole}.{fraction.rstrip('0').ljust(2, '0')}"
