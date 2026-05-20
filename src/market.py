"""
Simulated market environment for market-making experiments.

The mid-price follows geometric Brownian motion (GBM), and incoming market
orders arrive according to a Poisson process whose intensity decays
exponentially with the distance from mid (adverse-selection model).

References
----------
Avellaneda, M. & Stoikov, S. (2008). "High-frequency trading in a limit
order book." *Quantitative Finance*, 8(3), 217-224.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MarketConfig:
    """Parameters governing the simulated market.

    Attributes
    ----------
    s0 : float
        Initial mid-price (default 100).
    mu : float
        Drift of the mid-price process (annualised).
    sigma : float
        Volatility of the mid-price process (annualised).
    dt : float
        Time-step length in *years* (e.g. 1 second = 1/(252*6.5*3600)).
    T : float
        Total session length in *years*.
    tick_size : float
        Minimum price increment.
    kappa : float
        Order-arrival intensity decay parameter.  λ(δ) = A·exp(−κ·δ).
    A : float
        Baseline order-arrival intensity (orders per dt at δ = 0).
    seed : int | None
        Random seed for reproducibility.
    """

    s0: float = 100.0
    mu: float = 0.0
    sigma: float = 0.3
    dt: float = 1.0 / (252 * 6.5 * 3600)  # ≈ 1 second
    T: float = 1.0 / 252                    # ≈ 1 trading day
    tick_size: float = 0.01
    kappa: float = 1.5
    A: float = 140.0
    seed: Optional[int] = 42


# ---------------------------------------------------------------------------
# Market order representation
# ---------------------------------------------------------------------------

@dataclass
class MarketOrder:
    """A single incoming market order.

    Attributes
    ----------
    side : str
        ``'buy'`` (lifts the ask) or ``'sell'`` (hits the bid).
    size : float
        Order quantity (default 1.0 for unit-lot simplicity).
    timestamp : float
        Simulation time at which the order arrives.
    """

    side: str
    size: float = 1.0
    timestamp: float = 0.0


# ---------------------------------------------------------------------------
# Price path & order-flow generator
# ---------------------------------------------------------------------------

class Market:
    """Simulated market producing mid-price paths and random order flow.

    The mid-price evolves as GBM:

        dS = μ·S·dt + σ·S·dW

    Market orders arrive as independent Poisson streams on bid and ask sides.
    The arrival intensity on each side depends on the distance δ between the
    agent's quote and the current mid-price:

        λ(δ) = A · exp(−κ · δ)

    Parameters
    ----------
    config : MarketConfig
        Market environment parameters.
    """

    def __init__(self, config: MarketConfig | None = None) -> None:
        self.config = config or MarketConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self.n_steps = int(round(self.config.T / self.config.dt))
        self._generate_price_path()

    # ----- internal ---------------------------------------------------

    def _generate_price_path(self) -> None:
        """Pre-generate the full mid-price path via exact GBM solution."""
        cfg = self.config
        increments = (
            (cfg.mu - 0.5 * cfg.sigma ** 2) * cfg.dt
            + cfg.sigma * np.sqrt(cfg.dt) * self.rng.standard_normal(self.n_steps)
        )
        log_prices = np.empty(self.n_steps + 1)
        log_prices[0] = np.log(cfg.s0)
        np.cumsum(increments, out=log_prices[1:])
        log_prices[1:] += log_prices[0]
        self.prices = np.exp(log_prices)

    # ----- public API -------------------------------------------------

    def mid_price(self, step: int) -> float:
        """Return the mid-price at simulation step *step*."""
        return float(self.prices[step])

    def time_remaining(self, step: int) -> float:
        """Return (T − t) in years for the given step."""
        return max(self.config.T - step * self.config.dt, 0.0)

    def generate_order(
        self, step: int, bid_delta: float, ask_delta: float
    ) -> Optional[MarketOrder]:
        """Sample at most one market order for this time step.

        Parameters
        ----------
        bid_delta : float
            Distance from mid-price to the agent's bid quote.
        ask_delta : float
            Distance from mid-price to the agent's ask quote.

        Returns
        -------
        MarketOrder or None
            An order if one arrives; ``None`` otherwise.
        """
        cfg = self.config
        lambda_bid = cfg.A * np.exp(-cfg.kappa * bid_delta) * cfg.dt
        lambda_ask = cfg.A * np.exp(-cfg.kappa * ask_delta) * cfg.dt

        # Clamp probabilities to [0, 1]
        p_bid = min(float(lambda_bid), 1.0)
        p_ask = min(float(lambda_ask), 1.0)

        # Independent Bernoulli draws (Poisson approx for small dt)
        hit_bid = self.rng.random() < p_bid
        hit_ask = self.rng.random() < p_ask

        t = step * cfg.dt

        if hit_bid and hit_ask:
            # Both arrive — pick one at random
            if self.rng.random() < 0.5:
                return MarketOrder(side="sell", timestamp=t)
            return MarketOrder(side="buy", timestamp=t)
        if hit_bid:
            return MarketOrder(side="sell", timestamp=t)
        if hit_ask:
            return MarketOrder(side="buy", timestamp=t)
        return None

    def __len__(self) -> int:
        return self.n_steps
