# Avellaneda-Stoikov Market-Making Model — Derivation & Parameter Guide

## Overview

This document provides the mathematical foundation behind the optimal market-making framework implemented in this simulator, based on:

> Avellaneda, M. & Stoikov, S. (2008). *"High-frequency trading in a limit order book."* Quantitative Finance, 8(3), 217–224.

## Problem Setup

A market maker continuously posts bid and ask quotes in a limit order book. The fundamental challenge is the **inventory risk** trade-off:

- **Wider spreads** → higher profit per fill, but fewer fills (lower intensity).
- **Narrower spreads** → more fills, but thinner margin and more adverse selection risk.
- **Growing inventory** → increasing exposure to directional price moves.

The AS model solves for the *optimal* quoting policy that maximises the market maker's expected utility of terminal wealth under CARA (constant absolute risk aversion) preferences.

## Model Assumptions

| Component | Assumption |
|-----------|------------|
| Mid-price dynamics | Arithmetic Brownian motion: $dS_t = \sigma \, dW_t$ |
| Utility function | Exponential (CARA): $u(x) = -\exp(-\gamma x)$ |
| Order arrivals | Poisson process with intensity $\lambda(\delta) = A \cdot e^{-\kappa \delta}$ |
| Order size | Unit lots |
| Time horizon | Finite session $[0, T]$ |

### Parameters

| Symbol | Name | Interpretation |
|--------|------|----------------|
| $S_t$ | Mid-price | Current fair value of the asset |
| $q_t$ | Inventory | Net position (positive = long) |
| $\sigma$ | Volatility | Annualised standard deviation of mid-price |
| $\gamma$ | Risk aversion | Higher → more aggressive inventory reduction |
| $\kappa$ | Arrival decay | Higher → less sensitivity to spread width |
| $A$ | Arrival baseline | Order intensity when $\delta = 0$ |
| $T$ | Session end | Terminal time for utility maximisation |

## Derivation Sketch

### 1. Value Function

The market maker maximises:

$$V(t, x, q, s) = \sup_{\delta^b, \delta^a} \mathbb{E}\left[-\exp\left(-\gamma\left(X_T + q_T S_T\right)\right)\right]$$

where $X_T$ is terminal cash and $q_T S_T$ is mark-to-market inventory value.

### 2. Hamilton-Jacobi-Bellman (HJB) Equation

The HJB for the value function, incorporating Poisson jumps from fills:

$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2\frac{\partial^2 V}{\partial s^2} + \sup_{\delta^a}\left[\lambda(\delta^a)\left(V(q-1, x+s+\delta^a) - V\right)\right] + \sup_{\delta^b}\left[\lambda(\delta^b)\left(V(q+1, x-s+\delta^b) - V\right)\right] = 0$$

### 3. Reservation Price

Using the exponential utility ansatz, the **indifference price** (reservation price) is:

$$r_t = S_t - q_t \, \gamma \, \sigma^2 \, (T - t)$$

**Intuition**: When holding positive inventory ($q > 0$), the reservation price is *below* mid — the market maker values the asset less than fair value because they want to reduce exposure. This naturally skews quotes downward to favour selling.

### 4. Optimal Spread

The optimal symmetric half-spread around the reservation price:

$$\frac{\delta^*}{2} = \frac{1}{2\gamma}\ln\left(1 + \frac{\gamma}{\kappa}\right) + \frac{1}{2}\gamma\sigma^2(T-t)$$

Bid and ask are then:

$$\text{bid} = r_t - \frac{\delta^*}{2}, \qquad \text{ask} = r_t + \frac{\delta^*}{2}$$

### 5. Decomposing the Spread

The spread has two components:

1. **Information component**: $\frac{1}{2\gamma}\ln\left(1 + \frac{\gamma}{\kappa}\right)$ — compensates for adverse selection (depends on market microstructure via $\kappa$).
2. **Inventory component**: $\frac{1}{2}\gamma\sigma^2(T-t)$ — compensates for the risk of holding inventory over the remaining session.

## Parameter Tuning Guide

### Risk Aversion ($\gamma$)

| Regime | $\gamma$ | Behaviour |
|--------|----------|-----------|
| Aggressive | 0.01–0.05 | Tolerates large inventory, wide fill zone |
| Moderate | 0.05–0.5 | Balanced inventory control |
| Conservative | 0.5–5.0 | Rapidly unwinds inventory, narrow window |

### Order Intensity ($\kappa$)

- **Low $\kappa$** (e.g., 0.5): Liquid market — fills are relatively insensitive to spread. Agent can quote wider.
- **High $\kappa$** (e.g., 5.0): Illiquid — fills drop off sharply with spread. Agent is forced to quote tighter.

### Volatility ($\sigma$)

Higher volatility increases both the inventory penalty (wider skew) and the spread compensation (wider quotes). In volatile regimes, the AS agent naturally widens its quotes.

## Comparison with Baselines

| Strategy | Inventory Risk | Spread Optimality | Adverse Selection |
|----------|---------------|-------------------|-------------------|
| **Avellaneda-Stoikov** | ✅ Optimal via reservation price | ✅ Information + inventory decomposition | ✅ Poisson intensity model |
| **Constant Spread** | ❌ Ignores inventory | ❌ Fixed, no adaptation | ❌ No model |
| **Naïve Skew** | ⚠️ Linear heuristic | ❌ Fixed base spread | ❌ No model |

## References

1. Avellaneda, M. & Stoikov, S. (2008). "High-frequency trading in a limit order book." *Quantitative Finance*, 8(3), 217–224.
2. Guéant, O., Lehalle, C.-A., & Fernandez-Tapia, J. (2012). "Dealing with the inventory risk: a solution to the market making problem." *Mathematics and Financial Economics*, 7(4), 477–507.
3. Cartea, Á., Jaimungal, S., & Penalva, J. (2015). *Algorithmic and High-Frequency Trading.* Cambridge University Press.
