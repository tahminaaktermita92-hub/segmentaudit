"""Synthetic underwriting book for demos and tests. No real policyholder data is included."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_policies(n: int = 20000, seed: int = 11) -> pd.DataFrame:
    """Synthetic scored policies with three planted problems.

    * ``state == "TX"``: the model's score is noisy there (weaker ranking, miscalibrated).
    * ``age_band == "18-29"``: scores are shifted upward without a matching rise in losses,
      which lowers the approval rate for that band.
    * ``quarter == "2026Q4"``: the incoming population is riskier, so the score
      distribution drifts away from the earlier quarters.
    """
    rng = np.random.default_rng(seed)
    state = rng.choice(["NY", "NJ", "PA", "TX", "FL"], n, p=[0.3, 0.15, 0.2, 0.15, 0.2])
    tier = rng.choice(["preferred", "standard", "substandard"], n, p=[0.35, 0.45, 0.20])
    age = rng.choice(["18-29", "30-49", "50+"], n, p=[0.22, 0.45, 0.33])
    quarter = rng.choice(["2026Q1", "2026Q2", "2026Q3", "2026Q4"], n)
    risk = rng.normal(0, 1, n) + np.select([tier == "preferred", tier == "substandard"], [-0.6, 0.8], 0.0)
    risk = risk + 0.9 * (quarter == "2026Q4")  # the incoming population really is riskier in Q4
    p_true = 1 / (1 + np.exp(-(-2.2 + 1.1 * risk)))
    loss = (rng.random(n) < p_true).astype(int)

    signal = risk + rng.normal(0, 0.45, n)
    tx = state == "TX"
    signal[tx] = 0.25 * risk[tx] + rng.normal(0, 1.0, tx.sum())
    signal[age == "18-29"] += 0.7
    score = 1 / (1 + np.exp(-(-2.2 + 1.0 * signal)))
    approved = (score < 0.22).astype(int)
    return pd.DataFrame({"state": state, "tier": tier, "age_band": age, "quarter": quarter, "score": score.round(5),
                         "loss": loss, "approved": approved})
