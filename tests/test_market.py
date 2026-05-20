"""Tests for the simulated market environment."""

import numpy as np
import pytest

from src.market import Market, MarketConfig


class TestMarketConfig:
    """Verify default configuration values."""

    def test_defaults(self):
        cfg = MarketConfig()
        assert cfg.s0 == 100.0
        assert cfg.sigma == 0.3
        assert cfg.seed == 42

    def test_custom_config(self):
        cfg = MarketConfig(s0=50.0, sigma=0.5, seed=99)
        assert cfg.s0 == 50.0
        assert cfg.sigma == 0.5


class TestMarket:
    """Verify price-path generation and order sampling."""

    def test_price_path_length(self):
        cfg = MarketConfig(s0=100.0, T=1 / 252, seed=1)
        market = Market(cfg)
        assert len(market.prices) == market.n_steps + 1

    def test_initial_price(self):
        cfg = MarketConfig(s0=42.0, seed=1)
        market = Market(cfg)
        assert market.mid_price(0) == pytest.approx(42.0, rel=1e-10)

    def test_prices_positive(self):
        """GBM prices must be strictly positive."""
        cfg = MarketConfig(s0=100.0, sigma=0.5, seed=7)
        market = Market(cfg)
        assert np.all(market.prices > 0)

    def test_reproducibility(self):
        """Same seed → same prices."""
        m1 = Market(MarketConfig(seed=123))
        m2 = Market(MarketConfig(seed=123))
        np.testing.assert_array_equal(m1.prices, m2.prices)

    def test_different_seeds(self):
        """Different seeds → different prices."""
        m1 = Market(MarketConfig(seed=1))
        m2 = Market(MarketConfig(seed=2))
        assert not np.array_equal(m1.prices, m2.prices)

    def test_time_remaining_decreasing(self):
        market = Market(MarketConfig(seed=1))
        t0 = market.time_remaining(0)
        t1 = market.time_remaining(1)
        assert t0 > t1

    def test_time_remaining_non_negative(self):
        market = Market(MarketConfig(seed=1))
        assert market.time_remaining(market.n_steps) >= 0

    def test_generate_order_returns_none_or_order(self):
        """generate_order returns None or a MarketOrder."""
        market = Market(MarketConfig(seed=1))
        order = market.generate_order(0, bid_delta=0.05, ask_delta=0.05)
        if order is not None:
            assert order.side in ("buy", "sell")

    def test_wide_spread_fewer_fills(self):
        """Wider spreads should produce fewer fills on average."""
        np.random.seed(42)
        cfg = MarketConfig(seed=10, T=0.01)
        market = Market(cfg)

        narrow_fills = sum(
            1 for s in range(len(market))
            if market.generate_order(s, 0.01, 0.01) is not None
        )

        market2 = Market(cfg)  # re-create to reset RNG
        wide_fills = sum(
            1 for s in range(len(market2))
            if market2.generate_order(s, 1.0, 1.0) is not None
        )

        assert narrow_fills >= wide_fills
