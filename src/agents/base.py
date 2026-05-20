"""
Abstract base class for market-making agents.

Every agent must implement ``quote()`` which, given current market state,
returns a ``(bid_price, ask_price)`` pair.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List


@dataclass
class AgentState:
    """Mutable state tracked for every market-making agent.

    Attributes
    ----------
    inventory : float
        Current net position (positive = long, negative = short).
    cash : float
        Cumulative cash from trades (does *not* include mark-to-market).
    trades : list[dict]
        Full trade blotter: each entry records step, side, price, inventory.
    """

    inventory: float = 0.0
    cash: float = 0.0
    trades: List[dict] = field(default_factory=list)


class MarketMaker(ABC):
    """Base class for all market-making strategies.

    Subclasses implement the quoting logic in ``quote()``.  The simulation
    engine calls ``quote()`` each step, matches incoming orders, and invokes
    ``on_fill()`` to update the agent's state.

    Parameters
    ----------
    name : str
        Human-readable label used in analytics and plots.
    """

    def __init__(self, name: str = "BaseAgent") -> None:
        self.name = name
        self.state = AgentState()

    # ----- interface --------------------------------------------------

    @abstractmethod
    def quote(
        self,
        mid: float,
        inventory: float,
        sigma: float,
        time_remaining: float,
        step: int,
    ) -> tuple[float, float]:
        """Return ``(bid_price, ask_price)`` for this time step.

        Parameters
        ----------
        mid : float
            Current mid-price.
        inventory : float
            Current inventory position.
        sigma : float
            Annualised volatility estimate.
        time_remaining : float
            (T − t) in years.
        step : int
            Current simulation step index.
        """
        ...

    # ----- execution hooks --------------------------------------------

    def on_fill(self, step: int, side: str, price: float) -> None:
        """Called by the engine when a quote is filled.

        Parameters
        ----------
        side : str
            ``'buy'`` if the agent's *bid* was hit (agent buys),
            ``'sell'`` if the agent's *ask* was lifted (agent sells).
        price : float
            Execution price.
        """
        if side == "buy":
            self.state.inventory += 1.0
            self.state.cash -= price
        else:
            self.state.inventory -= 1.0
            self.state.cash += price

        self.state.trades.append(
            {
                "step": step,
                "side": side,
                "price": price,
                "inventory_after": self.state.inventory,
            }
        )

    def reset(self) -> None:
        """Reset agent state for a fresh simulation run."""
        self.state = AgentState()

    # ----- convenience ------------------------------------------------

    def mark_to_market(self, mid: float) -> float:
        """Total PnL = cash + inventory valued at current mid."""
        return self.state.cash + self.state.inventory * mid

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
