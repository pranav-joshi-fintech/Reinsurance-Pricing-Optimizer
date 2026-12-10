# Reinsurance Pricing Optimizer - see README.md for an overview and how to run it.
"""
Excess-of-loss (XoL) layer pricing on a book's aggregate loss distribution.

An excess-of-loss layer "L xs R" (limit L in excess of retention R) pays the
reinsurer's share of each loss above R, capped at L. The reinsurer covers the
band (R, R + L]; the cedent keeps everything below R and above R + L.

We price a tower of stacked layers on the simulated aggregate loss. Each layer's
price is its PURE PREMIUM (expected recovery) plus a RISK LOAD proportional to
the layer's tail severity, measured by expected shortfall. Dividing the price by
the layer limit gives the RATE ON LINE, the standard quote unit, which falls as
you go up the tower because higher layers are hit less often.

This is non-proportional reinsurance pricing: unlike a quota share that cedes a
flat fraction of every loss, an XoL tower buys protection exactly where the tail
is, which is why its price per dollar of cover varies layer by layer.
"""

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Layer:
    """One priced excess-of-loss layer."""
    retention: float          # attachment point R
    limit: float              # layer width L (pays losses in (R, R+L])
    pure_premium: float       # expected recovery E[min(max(loss-R,0), L)]
    expected_shortfall: float # average recovery in the worst tail of the layer
    technical_premium: float  # pure premium + risk load
    rate_on_line: float       # technical premium / limit


@dataclass
class Tower:
    """A stack of layers plus the cedent's gross/net tail comparison."""
    layers: List[Layer]
    total_technical_premium: float
    attachment: float               # bottom of the tower
    exhaustion: float               # top of the tower
    gross_tail: float               # expected shortfall of gross loss
    net_tail: float                 # expected shortfall of net loss after the tower
    tail_reduction: float           # gross_tail - net_tail
    beta: float


# Reinsurer recovery on layer (R, R+L] for each simulated loss.
def layer_recovery(losses: np.ndarray, retention: float, limit: float) -> np.ndarray:
    return np.minimum(np.maximum(losses - retention, 0.0), limit)


# Average of the worst (1 - beta) fraction of a sample (expected shortfall).
def _expected_shortfall(sample: np.ndarray, beta: float) -> float:
    ordered = np.sort(sample)
    cutoff = min(int(beta * len(ordered)), len(ordered) - 1)
    return float(ordered[cutoff:].mean())


# Price a single layer: pure premium + risk load scaled by its tail severity.
def price_layer(
    losses: np.ndarray,
    retention: float,
    limit: float,
    beta: float = 0.99,
    risk_lambda: float = 0.15,
) -> Layer:
    recovery = layer_recovery(losses, retention, limit)
    pure = float(recovery.mean())
    shortfall = _expected_shortfall(recovery, beta)
    technical = pure + risk_lambda * (shortfall - pure)
    return Layer(
        retention=round(retention, 2),
        limit=round(limit, 2),
        pure_premium=round(pure, 2),
        expected_shortfall=round(shortfall, 2),
        technical_premium=round(technical, 2),
        rate_on_line=round(technical / limit, 6) if limit > 0 else 0.0,
    )


# Price a tower of n_layers equal-width layers, attaching at the attach_quantile
# of the aggregate loss and exhausting at the exhaust_quantile.
def price_tower(
    losses: np.ndarray,
    n_layers: int = 4,
    attach_quantile: float = 0.80,
    exhaust_quantile: float = 0.995,
    beta: float = 0.99,
    risk_lambda: float = 0.15,
) -> Tower:
    attachment = float(np.quantile(losses, attach_quantile))
    exhaustion = float(np.quantile(losses, exhaust_quantile))
    width = (exhaustion - attachment) / n_layers
    layers = []
    retention = attachment
    for _ in range(n_layers):
        layers.append(price_layer(losses, retention, width, beta, risk_lambda))
        retention += width
    # the cedent keeps losses below the tower and above it; the tower eats the middle
    net = np.minimum(losses, attachment) + np.maximum(losses - exhaustion, 0.0)
    gross_tail = _expected_shortfall(losses, beta)
    net_tail = _expected_shortfall(net, beta)
    return Tower(
        layers=layers,
        total_technical_premium=round(sum(layer.technical_premium for layer in layers), 2),
        attachment=round(attachment, 2),
        exhaustion=round(exhaustion, 2),
        gross_tail=round(gross_tail, 2),
        net_tail=round(net_tail, 2),
        tail_reduction=round(gross_tail - net_tail, 2),
        beta=beta,
    )
