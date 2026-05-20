"""
Constant-spread baseline market maker.

Quotes a fixed symmetric half-spread around the mid-price regardless of
inventory, volatility, or time remaining.  Serves as a naïve benchmark
to isolate the value of the Avellaneda-Stoikov reservation-price
adjustment.
"""

from __future__ import annotations

from .base import MarketMaker


class ConstantSpread(MarketMaker):
    """Market maker that posts a fixed symmetric spread around mid.

    Parameters
    ----------
    half_spread : float
        Distance from mid to each quote (in price units).
    name : str
        Label for analytics.
    """

    def __init__(
        self,
        half_spread: float = 0.05,
        name: str = "Constant Spread",
    ) -> None:
        super().__init__(name=name)
        self.half_spread = half_spread

    def quote(
        self,
        mid: float,
        inventory: float,
        sigma: float,
        time_remaining: float,
        step: int,
    ) -> tuple[float, float]:
        """Return mid ± half_spread."""
        return (mid - self.half_spread, mid + self.half_spread)
