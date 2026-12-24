"""Money side of a retention campaign: which customers are worth contacting.

The costs are assumptions. Replace them with the figures of the business.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Costs:
    """Costs in any one currency; only their ratio changes the threshold.

    churner_gain: expected gain from contacting a customer who was going to leave, net of the offer.
    needless_offer: cost of an offer to a customer who would have stayed.
    """

    churner_gain: float = 5.0
    needless_offer: float = 1.0

    def __post_init__(self) -> None:
        if self.churner_gain <= 0 or self.needless_offer <= 0:
            raise ValueError("Both costs must be positive")

    @property
    def threshold(self) -> float:
        """Churn probability above which a contact pays off: C / (B + C)."""
        return self.needless_offer / (self.churner_gain + self.needless_offer)


def customer_profit(churned: np.ndarray, contacted: np.ndarray, costs: Costs) -> np.ndarray:
    """Profit from each customer compared with contacting nobody."""
    gain = np.where(np.asarray(churned) == 1, costs.churner_gain, -costs.needless_offer)
    return np.where(np.asarray(contacted), gain, 0.0)


def best_threshold(churned: np.ndarray, probability: np.ndarray, costs: Costs) -> float:
    """Threshold with the highest total profit on this sample (contact if probability >= threshold)."""
    churned, probability = np.asarray(churned), np.asarray(probability)
    order = np.argsort(-probability, kind="stable")
    total = np.cumsum(customer_profit(churned[order], np.ones(len(order), dtype=bool), costs))
    ranked = probability[order]
    # a cut is possible only between different probabilities
    is_cut = np.append(ranked[1:] != ranked[:-1], True)
    if total[is_cut].max() <= 0:
        return float(np.nextafter(ranked[0], np.inf))  # contacting nobody is best
    best = np.flatnonzero(is_cut)[np.argmax(total[is_cut])]
    return float(ranked[best])
