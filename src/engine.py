"""
Discrete-event simulation engine for market-making experiments.

Orchestrates the interaction between a ``Market`` environment and one or
more ``MarketMaker`` agents.  Each simulation step:

1. Read current mid-price.
2. Agent posts bid/ask quotes.
3. Market generates incoming order flow (Poisson process).
4. Engine matches fills and updates agent state.
5. Record step-level metrics.

Supports **batch Monte-Carlo** runs across multiple random seeds for
statistical analysis of strategy performance.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .market import Market, MarketConfig
from .agents.base import MarketMaker


# ---------------------------------------------------------------------------
# Step-level record
# ---------------------------------------------------------------------------

@dataclass
class StepRecord:
    """Single time-step snapshot for post-hoc analysis."""

    step: int
    time: float
    mid: float
    bid: float
    ask: float
    spread: float
    inventory: float
    cash: float
    mtm_pnl: float
    fill_side: Optional[str] = None  # 'buy', 'sell', or None


# ---------------------------------------------------------------------------
# Simulation result container
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """Output of a single simulation run.

    Attributes
    ----------
    agent_name : str
        Agent label.
    records : list[StepRecord]
        Per-step snapshots.
    final_pnl : float
        Mark-to-market PnL at session end.
    total_trades : int
        Number of fills.
    """

    agent_name: str
    records: List[StepRecord] = field(default_factory=list)
    final_pnl: float = 0.0
    total_trades: int = 0

    def to_dataframe(self) -> pd.DataFrame:
        """Convert step records to a DataFrame for analysis."""
        return pd.DataFrame([r.__dict__ for r in self.records])


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class SimulationEngine:
    """Run a market-making simulation for one or more agents.

    Parameters
    ----------
    config : MarketConfig
        Market environment configuration.

    Examples
    --------
    >>> from src.market import MarketConfig
    >>> from src.agents.avellaneda_stoikov import AvellanedaStoikov
    >>> engine = SimulationEngine(MarketConfig(seed=1))
    >>> result = engine.run(AvellanedaStoikov())
    >>> result.final_pnl  # doctest: +SKIP
    0.0123...
    """

    def __init__(self, config: MarketConfig | None = None) -> None:
        self.config = config or MarketConfig()

    def run(self, agent: MarketMaker) -> SimulationResult:
        """Execute a single simulation run for *agent*.

        The agent is **reset** before the run so it starts with zero
        inventory and cash.

        Returns
        -------
        SimulationResult
        """
        agent.reset()
        market = Market(self.config)

        result = SimulationResult(agent_name=agent.name)
        sigma = self.config.sigma

        for step in range(len(market)):
            mid = market.mid_price(step)
            t_rem = market.time_remaining(step)
            inv = agent.state.inventory

            # 1. Agent quotes
            bid, ask = agent.quote(mid, inv, sigma, t_rem, step)

            # Ensure bid < ask
            if bid >= ask:
                bid = mid - self.config.tick_size
                ask = mid + self.config.tick_size

            bid_delta = mid - bid
            ask_delta = ask - mid

            # 2. Generate market order
            order = market.generate_order(step, bid_delta, ask_delta)

            fill_side: Optional[str] = None

            # 3. Match
            if order is not None:
                if order.side == "sell":
                    # Incoming sell hits our bid → we buy
                    agent.on_fill(step, "buy", bid)
                    fill_side = "buy"
                else:
                    # Incoming buy lifts our ask → we sell
                    agent.on_fill(step, "sell", ask)
                    fill_side = "sell"

            # 4. Record
            mtm = agent.mark_to_market(mid)
            record = StepRecord(
                step=step,
                time=step * self.config.dt,
                mid=mid,
                bid=bid,
                ask=ask,
                spread=ask - bid,
                inventory=agent.state.inventory,
                cash=agent.state.cash,
                mtm_pnl=mtm,
                fill_side=fill_side,
            )
            result.records.append(record)

        # Final mark-to-market
        final_mid = market.mid_price(len(market))
        result.final_pnl = agent.mark_to_market(final_mid)
        result.total_trades = len(agent.state.trades)

        return result

    def run_batch(
        self,
        agent: MarketMaker,
        n_sims: int = 1000,
        base_seed: int = 0,
    ) -> List[SimulationResult]:
        """Run *n_sims* independent simulations with different seeds.

        Useful for Monte Carlo analysis of PnL distributions.

        Returns
        -------
        list[SimulationResult]
        """
        results: List[SimulationResult] = []
        for i in range(n_sims):
            cfg = copy.copy(self.config)
            cfg.seed = base_seed + i
            engine = SimulationEngine(cfg)
            results.append(engine.run(agent))
        return results
