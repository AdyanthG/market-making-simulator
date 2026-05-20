"""
Post-trade analytics for market-making simulations.

Provides functions for computing performance metrics (Sharpe, drawdown,
fill rate) and generating publication-quality comparison plots.
"""

from __future__ import annotations

from typing import List, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from .engine import SimulationResult


# ---------------------------------------------------------------------------
# Scalar performance metrics
# ---------------------------------------------------------------------------

def compute_metrics(result: SimulationResult) -> Dict[str, float]:
    """Compute standard performance metrics for a single simulation.

    Returns
    -------
    dict
        Keys: ``final_pnl``, ``sharpe``, ``max_drawdown``, ``total_trades``,
        ``fill_rate``, ``avg_spread``, ``avg_abs_inventory``.
    """
    df = result.to_dataframe()

    pnl_series = df["mtm_pnl"].values
    n = len(pnl_series)

    # Sharpe: annualised from per-step returns
    if n < 2:
        sharpe = 0.0
    else:
        returns = np.diff(pnl_series)
        if returns.std() > 0:
            sharpe = float(returns.mean() / returns.std() * np.sqrt(n))
        else:
            sharpe = 0.0

    # Max drawdown
    cummax = np.maximum.accumulate(pnl_series)
    drawdowns = cummax - pnl_series
    max_dd = float(drawdowns.max()) if len(drawdowns) > 0 else 0.0

    # Fill rate (fraction of steps with a fill)
    fills = df["fill_side"].notna().sum()
    fill_rate = float(fills / n) if n > 0 else 0.0

    return {
        "final_pnl": result.final_pnl,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "total_trades": result.total_trades,
        "fill_rate": fill_rate,
        "avg_spread": float(df["spread"].mean()),
        "avg_abs_inventory": float(df["inventory"].abs().mean()),
    }


def compute_batch_metrics(results: List[SimulationResult]) -> pd.DataFrame:
    """Compute metrics across a batch of Monte Carlo runs.

    Returns
    -------
    pd.DataFrame
        One row per simulation, columns are metric names.
    """
    rows = [compute_metrics(r) for r in results]
    return pd.DataFrame(rows)


def summary_table(
    agents_results: Dict[str, List[SimulationResult]],
) -> pd.DataFrame:
    """Create a comparison summary table across multiple agents.

    Parameters
    ----------
    agents_results : dict
        Maps agent name → list of SimulationResult (from batch runs).

    Returns
    -------
    pd.DataFrame
        Rows: agents.  Columns: mean ± std of each metric.
    """
    rows = []
    for name, results in agents_results.items():
        df = compute_batch_metrics(results)
        row = {"Agent": name}
        for col in df.columns:
            row[f"{col}_mean"] = df[col].mean()
            row[f"{col}_std"] = df[col].std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Agent")


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------

_COLORS = {
    "Avellaneda-Stoikov": "#2563eb",
    "Constant Spread": "#dc2626",
    "Naïve Skew": "#16a34a",
}


def _agent_color(name: str) -> str:
    return _COLORS.get(name, "#6b7280")


def plot_pnl_paths(
    agents_results: Dict[str, SimulationResult],
    title: str = "Cumulative PnL (Single Run)",
    save_path: str | None = None,
) -> plt.Figure:
    """Plot cumulative mark-to-market PnL for each agent (single run).

    Parameters
    ----------
    agents_results : dict
        Maps agent name → SimulationResult (single run).
    save_path : str, optional
        If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    for name, result in agents_results.items():
        df = result.to_dataframe()
        ax.plot(df["step"], df["mtm_pnl"], label=name,
                color=_agent_color(name), alpha=0.85, linewidth=1.2)

    ax.set_xlabel("Simulation Step", fontsize=11)
    ax.set_ylabel("Mark-to-Market PnL ($)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_inventory_paths(
    agents_results: Dict[str, SimulationResult],
    title: str = "Inventory Over Time",
    save_path: str | None = None,
) -> plt.Figure:
    """Plot inventory trajectory for each agent."""
    fig, ax = plt.subplots(figsize=(12, 4))

    for name, result in agents_results.items():
        df = result.to_dataframe()
        ax.plot(df["step"], df["inventory"], label=name,
                color=_agent_color(name), alpha=0.85, linewidth=1.0)

    ax.set_xlabel("Simulation Step", fontsize=11)
    ax.set_ylabel("Inventory (units)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_pnl_distributions(
    agents_batch: Dict[str, List[SimulationResult]],
    title: str = "PnL Distribution (Monte Carlo)",
    save_path: str | None = None,
) -> plt.Figure:
    """Histogram of final PnL across Monte Carlo simulations."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for name, results in agents_batch.items():
        pnls = [r.final_pnl for r in results]
        ax.hist(
            pnls, bins=40, alpha=0.55, label=name,
            color=_agent_color(name), edgecolor="white", linewidth=0.5,
        )

    ax.set_xlabel("Final PnL ($)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_spread_and_mid(
    result: SimulationResult,
    max_steps: int = 2000,
    title: str | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot bid/ask quotes overlaid on mid-price (zoomed window)."""
    df = result.to_dataframe().head(max_steps)
    title = title or f"Quotes vs Mid — {result.agent_name}"

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["step"], df["mid"], color="#374151", linewidth=1.0,
            label="Mid Price", alpha=0.7)
    ax.fill_between(df["step"], df["bid"], df["ask"],
                     alpha=0.2, color=_agent_color(result.agent_name),
                     label="Bid–Ask Spread")
    ax.plot(df["step"], df["bid"], color=_agent_color(result.agent_name),
            linewidth=0.4, alpha=0.6)
    ax.plot(df["step"], df["ask"], color=_agent_color(result.agent_name),
            linewidth=0.4, alpha=0.6)

    # Mark fills
    buys = df[df["fill_side"] == "buy"]
    sells = df[df["fill_side"] == "sell"]
    ax.scatter(buys["step"], buys["bid"], marker="^", s=12,
               color="#16a34a", zorder=5, label="Buy Fill")
    ax.scatter(sells["step"], sells["ask"], marker="v", s=12,
               color="#dc2626", zorder=5, label="Sell Fill")

    ax.set_xlabel("Simulation Step", fontsize=11)
    ax.set_ylabel("Price ($)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, frameon=True, fancybox=True, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
