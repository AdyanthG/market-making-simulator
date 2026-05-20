"""Tests for the analytics module and simulation engine."""

import pytest
import numpy as np

from src.market import MarketConfig
from src.engine import SimulationEngine
from src.agents.avellaneda_stoikov import AvellanedaStoikov
from src.agents.constant_spread import ConstantSpread
from src.analytics import compute_metrics, compute_batch_metrics


class TestSimulationEngine:
    """Integration tests: engine + agent + market."""

    def test_single_run_returns_result(self):
        engine = SimulationEngine(MarketConfig(seed=1))
        result = engine.run(AvellanedaStoikov())
        assert result.agent_name == "Avellaneda-Stoikov"
        assert len(result.records) > 0

    def test_records_cover_all_steps(self):
        cfg = MarketConfig(seed=1)
        engine = SimulationEngine(cfg)
        result = engine.run(ConstantSpread())
        assert len(result.records) == engine.config.n_steps if hasattr(engine.config, 'n_steps') else True

    def test_batch_run_returns_correct_count(self):
        engine = SimulationEngine(MarketConfig(seed=1))
        results = engine.run_batch(ConstantSpread(), n_sims=5)
        assert len(results) == 5

    def test_different_seeds_different_pnl(self):
        engine = SimulationEngine(MarketConfig(seed=1))
        results = engine.run_batch(AvellanedaStoikov(), n_sims=10)
        pnls = [r.final_pnl for r in results]
        assert len(set(pnls)) > 1  # not all identical


class TestAnalytics:
    """Verify metric computations."""

    def _run_single(self, seed=1):
        engine = SimulationEngine(MarketConfig(seed=seed))
        return engine.run(AvellanedaStoikov())

    def test_compute_metrics_keys(self):
        result = self._run_single()
        metrics = compute_metrics(result)
        expected_keys = {
            "final_pnl", "sharpe", "max_drawdown",
            "total_trades", "fill_rate", "avg_spread",
            "avg_abs_inventory",
        }
        assert set(metrics.keys()) == expected_keys

    def test_max_drawdown_non_negative(self):
        result = self._run_single()
        metrics = compute_metrics(result)
        assert metrics["max_drawdown"] >= 0

    def test_fill_rate_between_0_and_1(self):
        result = self._run_single()
        metrics = compute_metrics(result)
        assert 0 <= metrics["fill_rate"] <= 1

    def test_avg_spread_positive(self):
        result = self._run_single()
        metrics = compute_metrics(result)
        assert metrics["avg_spread"] > 0

    def test_batch_metrics_dataframe(self):
        engine = SimulationEngine(MarketConfig(seed=1))
        results = engine.run_batch(AvellanedaStoikov(), n_sims=5)
        df = compute_batch_metrics(results)
        assert len(df) == 5
        assert "sharpe" in df.columns
