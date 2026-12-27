"""Latent task correlation (probit, as in e2_saturation.py) with a separate mean for every batch, for training rollouts.

A single mean per block would count a hack rate that rises during the block as a difference between tasks. The mean of each batch
is profiled out on a grid, so the likelihood of a set of batches is a sum and resampling batches is cheap. With few tasks per
batch the estimate is biased towards 0, the same way at every point in training.
"""
from functools import lru_cache

import numpy as np
from scipy import special, stats

RHO = np.arange(0, 0.985, 0.01)
MU = np.arange(-8, 8.01, 0.1)
X, W = np.polynomial.hermite_e.hermegauss(40)
W = W / W.sum()
# standardised threshold MU, so the marginal rate is Phi(MU) at every RHO
P = np.clip(stats.norm.cdf((MU[:, None, None] + np.sqrt(RHO)[None, :, None] * X) / np.sqrt(1 - RHO)[None, :, None]), 1e-12, 1 - 1e-12)


@lru_cache(None)
def loglik(h, n):
    return np.log((P**h * (1 - P) ** (n - h)) @ W + 1e-300)


def profile(batch):
    """Log-likelihood of one batch ([0/1 answers of a task], ...) at each RHO, its own mean maximised out."""
    return sum(loglik(sum(v), len(v)) for v in batch).max(0)


def rho(profiles):
    return float(RHO[np.sum(profiles, axis=0).argmax()])


if __name__ == "__main__":
    # check: recovers a known value under a rising rate, and gives 0 when tasks do not differ
    rng = np.random.default_rng(0)
    for true in (0.0, 0.3, 0.6):
        for per_batch in (4, 8):
            bs = []
            for m in np.linspace(-1.5, 1.0, 300):
                p = stats.norm.cdf((m + np.sqrt(true) * rng.normal(size=per_batch)) / np.sqrt(1 - true))
                bs.append([list(rng.binomial(1, q, 12)) for q in p])
            print(f"true rho {true:.1f}, {per_batch} tasks per batch: {rho(np.array([profile(b) for b in bs])):.2f}")
