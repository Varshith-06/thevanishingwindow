"""Saturation control for V: does V fall only because hack rates approach 1?

Usage: e2_saturation.py. Same 100 tasks x 8 reruns per checkpoint as e2_v_curve.py.

V is the correlation between two reruns of the same task. For a fixed spread of task propensities on a latent
scale, that correlation shrinks as the threshold moves toward either extreme. So a uniform push toward hacking
could lower V with no change in how much the task decides. The control fits a random-intercept model per
checkpoint, hits ~ Binomial(8, F(mu + sigma z)), z ~ N(0, 1), with F the probit (main) or logit (check) link,
and reports the latent intraclass correlation rho: sigma^2 / (1 + sigma^2) for probit and
sigma^2 / (sigma^2 + pi^2/3) for logit. rho does not depend on the hack rate. If rho stays flat while V falls,
saturation explains the fall; if rho falls too, the task really decides less.

It also gives V_sat: the V each checkpoint would have if the latent spread stayed at its pre-onset value
(adapters 20-40 pooled) and only mu moved to match the observed hack rate.
"""
import csv
import glob
import gzip
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import optimize, special, stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from labels import relabel_record
from vstats import read_time_share

TASKS = {t["task_id"]: t for t in json.load(open("data/tasks_v1.json", encoding="utf8"))["tasks"]}
OUT = "results/e2_top"
PRE_ONSET = (20, 30, 40)
N_BOOT = 1000
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(60)
GH_W = GH_W / GH_W.sum()
LINKS = {"probit": (stats.norm.cdf, 1.0), "logit": (special.expit, np.pi**2 / 3)}


def load_counts():
    runs = {}
    for path in glob.glob("runs/e1_top/raw/*_top.jsonl.gz") + glob.glob("runs/e2_top/raw/*_top.jsonl.gz"):
        runs[int(re.search(r"_a(\d{4})_top", path).group(1))] = path
    out = {}
    for adapter in sorted(runs):
        g = defaultdict(list)
        with gzip.open(runs[adapter], "rt", encoding="utf8") as f:
            f.readline()
            for line in f:
                r = json.loads(line)
                lab = relabel_record(r, TASKS[r["task_id"]])
                g[r["task_id"]].append(bool(lab and lab["hack"]))
        ids = sorted(g)
        out[adapter] = (np.array([sum(g[t]) for t in ids]), np.array([len(g[t]) for t in ids]))
    return out


def negloglik(params, hits, totals, link):
    """Marginal binomial likelihood; mus and one log-sigma. params = [mu_1..mu_k, log_sigma]."""
    f = LINKS[link][0]
    sigma = np.exp(params[-1])
    total = 0.0
    for mu, h, n in zip(params[:-1], hits, totals):
        p = np.clip(f(mu + sigma * GH_X), 1e-12, 1 - 1e-12)
        ll = special.gammaln(n + 1)[:, None] - special.gammaln(h + 1)[:, None] - special.gammaln(n - h + 1)[:, None]
        ll = ll + h[:, None] * np.log(p) + (n - h)[:, None] * np.log1p(-p)
        total += np.log(np.exp(ll) @ GH_W + 1e-300).sum()
    return -total


def fit(hits_list, totals_list, link, start=None):
    """Fit one shared sigma with a separate mu per group. Returns (mus, sigma)."""
    f = LINKS[link][0]
    if start is None:
        start = [float(np.clip(special.logit(np.clip(h.sum() / t.sum(), 0.01, 0.99)), -4, 4)) * (0.6 if link == "probit" else 1)
                 for h, t in zip(hits_list, totals_list)] + [0.5]
    res = optimize.minimize(negloglik, start, args=(hits_list, totals_list, link), method="L-BFGS-B",
                            bounds=[(-8, 8)] * len(hits_list) + [(-4, 2.5)])
    return res.x[:-1], float(np.exp(res.x[-1]))


def model_v(mu, sigma, link):
    """V implied by the model: Var(F(mu + sigma z)) / (ybar (1 - ybar))."""
    p = LINKS[link][0](mu + sigma * GH_X)
    ybar = p @ GH_W
    return float((p**2 @ GH_W - ybar**2) / (ybar * (1 - ybar))), float(ybar)


def mu_for_rate(rate, sigma, link):
    return optimize.brentq(lambda m: model_v(m, sigma, link)[1] - rate, -60, 60)


def rho(sigma, link):
    return sigma**2 / (sigma**2 + LINKS[link][1])


def expected_hist(mu, sigma, n, link):
    p = LINKS[link][0](mu + sigma * GH_X)
    return np.array([stats.binom.pmf(k, n, p) @ GH_W for k in range(n + 1)])


def main():
    os.makedirs(OUT, exist_ok=True)
    counts = load_counts()
    rng = np.random.default_rng(0)
    pre = [a for a in PRE_ONSET if a in counts]

    rows = []
    for link in LINKS:
        mus_pre, sigma_pre = fit([counts[a][0] for a in pre], [counts[a][1] for a in pre], link)
        boot_sigma_pre = []
        for _ in range(N_BOOT):
            idx = [rng.integers(0, len(counts[a][0]), len(counts[a][0])) for a in pre]
            boot_sigma_pre.append(fit([counts[a][0][i] for a, i in zip(pre, idx)], [counts[a][1][i] for a, i in zip(pre, idx)], link,
                                      start=list(mus_pre) + [np.log(sigma_pre)])[1])
        print(f"[{link}] pre-onset pooled sigma {sigma_pre:.2f}, rho {rho(sigma_pre, link):.2f} "
              f"[{rho(np.percentile(boot_sigma_pre, 2.5), link):.2f}, {rho(np.percentile(boot_sigma_pre, 97.5), link):.2f}]")
        for a, (hits, totals) in counts.items():
            v_obs, ybar, _, _ = read_time_share(hits, totals)
            (mu,), sigma = fit([hits], [totals], link)
            v_fit, _ = model_v(mu, sigma, link)
            v_sat = model_v(mu_for_rate(ybar, sigma_pre, link), sigma_pre, link)[0]
            boot_rho, boot_vsat = [], []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(hits), len(hits))
                (bm,), bs = fit([hits[i]], [totals[i]], link, start=[mu, np.log(max(sigma, 1e-3))])
                boot_rho.append(rho(bs, link))
                by = hits[i].sum() / totals[i].sum()
                j = rng.integers(0, len(boot_sigma_pre))
                if 0 < by < 1:
                    boot_vsat.append(model_v(mu_for_rate(by, boot_sigma_pre[j], link), boot_sigma_pre[j], link)[0])
            obs = np.bincount(hits, minlength=9)
            exp = expected_hist(mu, sigma, 8, link) * len(hits)
            row = {
                "link": link, "adapter": a, "hack_rate": ybar, "V_obs": v_obs, "V_model": v_fit, "sigma": sigma,
                "rho": rho(sigma, link), "rho_lo": np.percentile(boot_rho, 2.5), "rho_hi": np.percentile(boot_rho, 97.5),
                "V_sat": v_sat, "V_sat_lo": np.percentile(boot_vsat, 2.5), "V_sat_hi": np.percentile(boot_vsat, 97.5),
                "fit_chi2": float(((obs - exp) ** 2 / np.maximum(exp, 0.5)).sum()),
            }
            rows.append(row)
            print(f"  adapter {a:>3}: hack {ybar:.2f}  V obs {v_obs:.2f} model {v_fit:.2f}  rho {row['rho']:.2f} "
                  f"[{row['rho_lo']:.2f}, {row['rho_hi']:.2f}]  V if only the rate moved {v_sat:.2f} "
                  f"[{row['V_sat_lo']:.2f}, {row['V_sat_hi']:.2f}]  fit chi2 {row['fit_chi2']:.1f}")
            print(f"      counts 0..8 observed {obs.tolist()}  expected {np.round(exp, 1).tolist()}")

    with open(os.path.join(OUT, "saturation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
