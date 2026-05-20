"""Tests for market-making agents."""

import pytest
import numpy as np

from src.agents.base import MarketMaker, AgentState
from src.agents.avellaneda_stoikov import AvellanedaStoikov
from src.agents.constant_spread import ConstantSpread
from src.agents.naive_skew import NaiveSkew


# ---------------------------------------------------------------------------
# Base agent tests
# ---------------------------------------------------------------------------

class TestAgentState:
    def test_initial_state(self):
        state = AgentState()
        assert state.inventory == 0.0
        assert state.cash == 0.0
        assert state.trades == []


# ---------------------------------------------------------------------------
# Avellaneda-Stoikov
# ---------------------------------------------------------------------------

class TestAvellanedaStoikov:
    def setup_method(self):
        self.agent = AvellanedaStoikov(gamma=0.1, kappa=1.5)

    def test_symmetric_at_zero_inventory(self):
        """With zero inventory, quotes should be symmetric around mid."""
        bid, ask = self.agent.quote(
            mid=100.0, inventory=0.0, sigma=0.3,
            time_remaining=0.004, step=0,
        )
        mid = 100.0
        assert ask - mid == pytest.approx(mid - bid, abs=1e-10)

    def test_long_inventory_skews_down(self):
        """Positive inventory → reservation price < mid → lower bid & ask."""
        bid_zero, ask_zero = self.agent.quote(
            mid=100.0, inventory=0.0, sigma=0.3,
            time_remaining=0.004, step=0,
        )
        bid_long, ask_long = self.agent.quote(
            mid=100.0, inventory=5.0, sigma=0.3,
            time_remaining=0.004, step=0,
        )
        # Both quotes shift down to encourage selling
        assert bid_long < bid_zero
        assert ask_long < ask_zero

    def test_short_inventory_skews_up(self):
        """Negative inventory → reservation price > mid → higher quotes."""
        bid_zero, ask_zero = self.agent.quote(
            mid=100.0, inventory=0.0, sigma=0.3,
            time_remaining=0.004, step=0,
        )
        bid_short, ask_short = self.agent.quote(
            mid=100.0, inventory=-5.0, sigma=0.3,
            time_remaining=0.004, step=0,
        )
        assert bid_short > bid_zero
        assert ask_short > ask_zero

    def test_higher_gamma_wider_skew(self):
        """Higher risk aversion should produce more aggressive skewing."""
        agent_low = AvellanedaStoikov(gamma=0.05, kappa=1.5)
        agent_high = AvellanedaStoikov(gamma=0.5, kappa=1.5)

        _, ask_low = agent_low.quote(100.0, 5.0, 0.3, 0.004, 0)
        _, ask_high = agent_high.quote(100.0, 5.0, 0.3, 0.004, 0)

        # High gamma with long inventory → lower ask (more eager to sell)
        assert ask_high < ask_low

    def test_bid_below_ask(self):
        """Quotes must maintain bid < ask."""
        bid, ask = self.agent.quote(100.0, 0.0, 0.3, 0.004, 0)
        assert bid < ask

    def test_spread_positive(self):
        """Spread must always be positive."""
        for inv in [-10, -1, 0, 1, 10]:
            bid, ask = self.agent.quote(100.0, inv, 0.3, 0.004, 0)
            assert ask - bid > 0


# ---------------------------------------------------------------------------
# Constant Spread
# ---------------------------------------------------------------------------

class TestConstantSpread:
    def test_symmetric_spread(self):
        agent = ConstantSpread(half_spread=0.05)
        bid, ask = agent.quote(100.0, 5.0, 0.3, 0.004, 0)
        assert bid == pytest.approx(99.95)
        assert ask == pytest.approx(100.05)

    def test_ignores_inventory(self):
        """Constant spread should be independent of inventory."""
        agent = ConstantSpread(half_spread=0.1)
        _, ask_0 = agent.quote(100.0, 0.0, 0.3, 0.004, 0)
        _, ask_10 = agent.quote(100.0, 10.0, 0.3, 0.004, 0)
        assert ask_0 == ask_10


# ---------------------------------------------------------------------------
# Naive Skew
# ---------------------------------------------------------------------------

class TestNaiveSkew:
    def test_zero_inventory_symmetric(self):
        agent = NaiveSkew(half_spread=0.05, skew_per_unit=0.01)
        bid, ask = agent.quote(100.0, 0.0, 0.3, 0.004, 0)
        assert bid == pytest.approx(99.95)
        assert ask == pytest.approx(100.05)

    def test_long_inventory_skews_down(self):
        agent = NaiveSkew(half_spread=0.05, skew_per_unit=0.01)
        bid_0, _ = agent.quote(100.0, 0.0, 0.3, 0.004, 0)
        bid_5, _ = agent.quote(100.0, 5.0, 0.3, 0.004, 0)
        assert bid_5 < bid_0


# ---------------------------------------------------------------------------
# Fill handling
# ---------------------------------------------------------------------------

class TestFillHandling:
    def test_buy_fill_updates_state(self):
        agent = ConstantSpread()
        agent.on_fill(step=0, side="buy", price=99.95)
        assert agent.state.inventory == 1.0
        assert agent.state.cash == -99.95
        assert len(agent.state.trades) == 1

    def test_sell_fill_updates_state(self):
        agent = ConstantSpread()
        agent.on_fill(step=0, side="sell", price=100.05)
        assert agent.state.inventory == -1.0
        assert agent.state.cash == 100.05

    def test_mark_to_market(self):
        agent = ConstantSpread()
        agent.on_fill(step=0, side="buy", price=99.0)
        # Bought at 99, now mid=100 → PnL = -99 + 1*100 = 1.0
        assert agent.mark_to_market(100.0) == pytest.approx(1.0)

    def test_reset(self):
        agent = ConstantSpread()
        agent.on_fill(step=0, side="buy", price=99.0)
        agent.reset()
        assert agent.state.inventory == 0.0
        assert agent.state.cash == 0.0
        assert agent.state.trades == []
