# Market-Making Simulator

**Avellaneda-Stoikov optimal market-making framework** with inventory risk control, adverse selection modeling, and baseline benchmarking.

Implements the continuous-time optimal quoting strategy from [Avellaneda & Stoikov (2008)](https://doi.org/10.1080/14697680701381228) and benchmarks it against naïve market-making strategies in a simulated limit order book environment.

---

## Key Features

- **Avellaneda-Stoikov optimal quoting** — reservation price with inventory-adjusted spread derived from CARA utility maximization
- **Simulated market** — GBM mid-price dynamics with Poisson order arrivals decaying exponentially with spread (adverse selection)
- **Baseline strategies** — constant-spread and linear inventory-skew agents for controlled comparison
- **Monte Carlo analysis** — batch simulation across hundreds of seeds with PnL distribution, Sharpe ratio, max drawdown, and fill-rate statistics
- **Publication-quality plots** — PnL paths, inventory trajectories, quote visualization, and distributional analysis

---

## Results

### PnL Comparison (Single Run)

The AS agent dynamically adjusts its quotes based on inventory and volatility, capturing spread while managing directional risk:

![PnL Comparison](figures/pnl_comparison.png)

### Quote Dynamics

Bid/ask quotes (blue band) skew around mid-price in response to inventory, with fills marked as triangles:

![Quotes vs Mid](figures/quotes_vs_mid.png)

### Inventory Control

The AS agent's reservation-price mechanism naturally mean-reverts inventory, while baselines accumulate unbounded exposure:

![Inventory](figures/inventory_comparison.png)

### Monte Carlo PnL Distribution (500 simulations)

The AS agent exhibits higher mean PnL and tighter downside risk across 500 independent simulation runs:

![PnL Distributions](figures/pnl_distributions.png)

---

## Mathematical Framework

### Reservation Price

The market maker's indifference price adjusts the mid for inventory risk:

```
r = S − q · γ · σ² · (T − t)
```

### Optimal Spread

The spread balances adverse selection against fill probability:

```
δ/2 = (1/2γ) · ln(1 + γ/κ) + (1/2) · γ · σ² · (T − t)
```

### Optimal Quotes

```
bid = r − δ/2,    ask = r + δ/2
```

**Parameters**: `γ` (risk aversion), `κ` (order-arrival decay), `σ` (volatility), `T−t` (time remaining).

For full derivations and parameter tuning guide, see [`docs/model_notes.md`](docs/model_notes.md).

---

## Project Structure

```
├── src/
│   ├── market.py                  # GBM mid-price + Poisson order arrivals
│   ├── engine.py                  # Discrete-event simulation engine
│   ├── analytics.py               # PnL, Sharpe, drawdown, plotting
│   └── agents/
│       ├── base.py                # Abstract MarketMaker base class
│       ├── avellaneda_stoikov.py   # AS optimal quoting
│       ├── constant_spread.py     # Fixed-spread baseline
│       └── naive_skew.py          # Linear inventory-skew baseline
├── tests/                         # pytest suite (35 tests)
├── docs/model_notes.md            # Full derivation & parameter guide
├── figures/                       # Pre-generated plots
└── generate_figures.py            # Regenerate all plots
```

---

## Quick Start

### Install

```bash
git clone https://github.com/AdyanthG/market-making-simulator.git
cd market-making-simulator
pip install -r requirements.txt
```

### Run a Simulation

```python
from src.market import MarketConfig
from src.engine import SimulationEngine
from src.agents.avellaneda_stoikov import AvellanedaStoikov
from src.analytics import compute_metrics

# Configure market
config = MarketConfig(s0=100.0, sigma=0.3, seed=42)

# Run simulation
engine = SimulationEngine(config)
result = engine.run(AvellanedaStoikov(gamma=0.1, kappa=1.5))

# Analyse
metrics = compute_metrics(result)
print(f"PnL: ${metrics['final_pnl']:.2f}")
print(f"Sharpe: {metrics['sharpe']:.2f}")
print(f"Max Drawdown: ${metrics['max_drawdown']:.2f}")
print(f"Fill Rate: {metrics['fill_rate']:.4f}")
```

### Monte Carlo Comparison

```python
from src.agents.constant_spread import ConstantSpread
from src.agents.naive_skew import NaiveSkew
from src.analytics import summary_table

agents = {
    "AS": AvellanedaStoikov(gamma=0.1, kappa=1.5),
    "Constant": ConstantSpread(half_spread=0.05),
    "Skew": NaiveSkew(half_spread=0.05, skew_per_unit=0.01),
}

batch = {}
for name, agent in agents.items():
    batch[name] = engine.run_batch(agent, n_sims=500)

print(summary_table(batch))
```

### Run Tests

```bash
pytest tests/ -v
```

---

## References

1. Avellaneda, M. & Stoikov, S. (2008). "High-frequency trading in a limit order book." *Quantitative Finance*, 8(3), 217–224.
2. Guéant, O., Lehalle, C.-A., & Fernandez-Tapia, J. (2012). "Dealing with the inventory risk." *Mathematics and Financial Economics*.
3. Cartea, Á., Jaimungal, S., & Penalva, J. (2015). *Algorithmic and High-Frequency Trading.* Cambridge University Press.

---

## License

[MIT](LICENSE)
