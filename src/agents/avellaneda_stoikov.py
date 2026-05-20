"""
Avellaneda-Stoikov optimal market-making agent.

Implements the continuous-time optimal quoting framework from:

    Avellaneda, M. & Stoikov, S. (2008). "High-frequency trading in a
    limit order book." *Quantitative Finance*, 8(3), 217-224.

The agent computes a **reservation price** that adjusts the mid-price for
inventory risk, and an **optimal spread** that balances adverse selection
against fill probability.

Key equations
-------------
Reservation price:
    r = s − q · γ · σ² · (T − t)

Optimal half-spread:
    δ/2 = (1/(2γ)) · ln(1 + γ/κ)  +  (1/2) · γ · σ² · (T − t)

Bid/Ask:
    bid = r − δ/2
    ask = r + δ/2
"""

from __future__ import annotations

import numpy as np
from .base import MarketMaker


class AvellanedaStoikov(MarketMaker):
    """Optimal market maker using the Avellaneda-Stoikov framework.

    Parameters
    ----------
    gamma : float
        Inventory risk-aversion parameter.  Higher values penalise inventory
        more aggressively, producing tighter skew.
    kappa : float
        Order-arrival intensity decay.  Should match the market's κ for
        consistency, but can be tuned independently.
    name : str
        Label for analytics.

    Examples
    --------
    >>> agent = AvellanedaStoikov(gamma=0.1, kappa=1.5)
    >>> bid, ask = agent.quote(mid=100.0, inventory=2, sigma=0.3,
    ...                        time_remaining=0.003, step=0)
    >>> ask > bid
    True
    """

    def __init__(
        self,
        gamma: float = 0.1,
        kappa: float = 1.5,
        name: str = "Avellaneda-Stoikov",
    ) -> None:
        super().__init__(name=name)
        self.gamma = gamma
        self.kappa = kappa

    def quote(
        self,
        mid: float,
        inventory: float,
        sigma: float,
        time_remaining: float,
        step: int,
    ) -> tuple[float, float]:
        """Compute optimal bid and ask prices.

        Returns
        -------
        (bid, ask) : tuple[float, float]
        """
        gamma = self.gamma
        kappa = self.kappa
        var = sigma ** 2

        # Reservation price: adjust mid for inventory risk
        reservation = mid - inventory * gamma * var * time_remaining

        # Optimal symmetric half-spread
        half_spread = (
            (1.0 / (2.0 * gamma)) * np.log(1.0 + gamma / kappa)
            + 0.5 * gamma * var * time_remaining
        )

        bid = reservation - half_spread
        ask = reservation + half_spread

        return (bid, ask)
