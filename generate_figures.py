#!/usr/bin/env python3
"""Generate all figures for the README and documentation."""

import sys
import os
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.market import MarketConfig
from src.engine import SimulationEngine
from src.agents.avellaneda_stoikov import AvellanedaStoikov
from src.agents.constant_spread import ConstantSpread
from src.agents.naive_skew import NaiveSkew
from src.analytics import (
    plot_pnl_paths,
    plot_inventory_paths,
    plot_pnl_distributions,
    plot_spread_and_mid,
    summary_table,
    compute_batch_metrics,
)

FIGURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIGURES, exist_ok=True)


def main():
    print("Generating figures for market-making-simulator...")

    # ----- Agents -----
    as_agent = AvellanedaStoikov(gamma=0.1, kappa=1.5)
    cs_agent = ConstantSpread(half_spread=0.05)
    ns_agent = NaiveSkew(half_spread=0.05, skew_per_unit=0.01)

    cfg = MarketConfig(s0=100.0, sigma=0.3, seed=42)

    # ----- Single run comparison -----
    print("  Running single-path comparison...")
    engine = SimulationEngine(cfg)
    results = {
        "Avellaneda-Stoikov": engine.run(as_agent),
        "Constant Spread": SimulationEngine(cfg).run(cs_agent),
        "Naïve Skew": SimulationEngine(cfg).run(ns_agent),
    }

    plot_pnl_paths(results, save_path=os.path.join(FIGURES, "pnl_comparison.png"))
    print("    ✓ pnl_comparison.png")

    plot_inventory_paths(results, save_path=os.path.join(FIGURES, "inventory_comparison.png"))
    print("    ✓ inventory_comparison.png")

    plot_spread_and_mid(
        results["Avellaneda-Stoikov"], max_steps=3000,
        save_path=os.path.join(FIGURES, "quotes_vs_mid.png"),
    )
    print("    ✓ quotes_vs_mid.png")

    # ----- Monte Carlo -----
    print("  Running Monte Carlo (500 sims × 3 agents)...")
    n_sims = 500
    batch_results = {}
    for agent in [as_agent, cs_agent, ns_agent]:
        batch_results[agent.name] = SimulationEngine(cfg).run_batch(
            agent, n_sims=n_sims, base_seed=0
        )

    plot_pnl_distributions(batch_results, save_path=os.path.join(FIGURES, "pnl_distributions.png"))
    print("    ✓ pnl_distributions.png")

    # ----- Summary table -----
    table = summary_table(batch_results)
    print("\n  Summary statistics (500 sims):")
    print(table.to_string())

    print(f"\nAll figures saved to {FIGURES}/")


if __name__ == "__main__":
    main()
