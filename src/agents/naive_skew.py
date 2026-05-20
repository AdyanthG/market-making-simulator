"""
Naïve inventory-skew baseline market maker.

Applies a simple linear skew proportional to current inventory on top
of a fixed base spread.  Unlike Avellaneda-Stoikov, the skew has no
theoretical optimality guarantee — it just heuristically pushes quotes
toward reducing the position.

Serves as a second benchmark to show that *structured* inventory
management (AS) outperforms *ad-hoc* linear skew.
"""

from __future__ import annotations

from .base import MarketMaker


class NaiveSkew(MarketMaker):
    """Market maker with linear inventory-proportional quote skew.

    Parameters
    ----------
    half_spread : float
        Base half-spread before skew adjustment (in price units).
    skew_per_unit : float
        Additional mid-point shift per unit of inventory.  Positive
        inventory shifts the midpoint *down* (favour selling).
    name : str
        Label for analytics.
    """

    def __init__(
        self,
        half_spread: float = 0.05,
        skew_per_unit: float = 0.01,
        name: str = "Naïve Skew",
    ) -> None:
        super().__init__(name=name)
        self.half_spread = half_spread
        self.skew_per_unit = skew_per_unit

    def quote(
        self,
        mid: float,
        inventory: float,
        sigma: float,
        time_remaining: float,
        step: int,
    ) -> tuple[float, float]:
        """Return skewed bid/ask: mid shifted by −skew·q ± half_spread."""
        skew = -self.skew_per_unit * inventory
        adjusted_mid = mid + skew
        return (adjusted_mid - self.half_spread, adjusted_mid + self.half_spread)
