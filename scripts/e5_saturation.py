"""Saturation control for the 14B run: does V fall only because hack rates approach 1?

Usage: e5_saturation.py. Same random-intercept model as e2_saturation.py, for the narrow and wide hack labels.

Two differences from the 8B control. Reference spread: until a pre-onset step is sampled, the "only the rate
moved" V uses step 84 alone and steps 84+86 pooled. Paired tests: rho is refit on the same resampled tasks at
every step, so the change in rho between two steps gets its own 95% interval.
Writes results/e5_top/saturation.csv and saturation_rho_change.csv.
"""
import csv
import glob
import gzip
import json
import os
import re
import sys
import textwrap
import warnings
from concurrent.futures import ProcessPoolExecutor

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
warnings.filterwarnings("ignore", category=SyntaxWarning)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2_saturation as e2
from e3_hardcode_audit import hardcoded
from labels import extract_code, relabel_record
from vstats import read_time_share

OUT = "results/e5_top"
REFS = {"80": (80,), "84": (84,), "84+86": (84, 86)}
N_BOOT = 1000


def analyze(job):
    label, link, ids, hits, totals = job
    steps = sorted(hits)
    n = len(ids)
    fit1 = lambda s, i, start=None: e2.fit([hits[s][i]], [totals[s][i]], link, start)
    every = np.arange(n)
    point = {s: fit1(s, every) for s in steps}
    ref_fit = {k: e2.fit([hits[s] for s in r], [totals[s] for s in r], link) for k, r in REFS.items()}
    v_sat = lambda rate, sigma: e2.model_v(e2.mu_for_rate(rate, sigma, link), sigma, link)[0]
    rhos = {s: [] for s in steps}
    sats = {(s, k): [] for s in steps for k in REFS}
    gaps = {(s, k): [] for s in steps for k in REFS}
    rng = np.random.default_rng(0)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        ref = {k: e2.fit([hits[s][i] for s in r], [totals[s][i] for s in r], link,
                         start=list(ref_fit[k][0]) + [np.log(ref_fit[k][1])])[1] for k, r in REFS.items()}
        for s in steps:
            (mu,), sig = point[s]
            rhos[s].append(e2.rho(fit1(s, i, [mu, np.log(max(sig, 1e-2))])[1], link))
            v, rate, _, _ = read_time_share(hits[s][i], totals[s][i])
            for k in REFS:
                sat = v_sat(rate, ref[k]) if 0 < rate < 1 else np.nan
                sats[s, k].append(sat)
                gaps[s, k].append(v - sat)
    ci = lambda x: (np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5))
    rows, diffs = [], []
    for s in steps:
        (mu,), sig = point[s]
        v, rate, _, _ = read_time_share(hits[s], totals[s])
        obs = np.bincount(hits[s], minlength=9)
        exp = e2.expected_hist(mu, sig, 8, link) * n
        row = {"label": label, "link": link, "step": s, "hack_rate": rate, "V_obs": v, "V_model": e2.model_v(mu, sig, link)[0],
               "rho": e2.rho(sig, link)}
        row["rho_lo"], row["rho_hi"] = ci(rhos[s])
        for k in REFS:
            row[f"V_sat_{k}"] = v_sat(rate, ref_fit[k][1])
            row[f"V_sat_{k}_lo"], row[f"V_sat_{k}_hi"] = ci(sats[s, k])
            row[f"V_minus_sat_{k}"] = v - row[f"V_sat_{k}"]
            row[f"V_minus_sat_{k}_lo"], row[f"V_minus_sat_{k}_hi"] = ci(gaps[s, k])
        row["fit_chi2"] = float(((obs - exp) ** 2 / np.maximum(exp, 0.5)).sum())
        row["counts_0_to_8"] = " ".join(map(str, obs))
        rows.append(row)
    for a in steps:
        for b in steps:
            if a < b:
                d = np.array(rhos[b]) - np.array(rhos[a])
                lo, hi = ci(d)
                diffs.append({"label": label, "link": link, "from": a, "to": b,
                              "rho_change": e2.rho(point[b][1], link) - e2.rho(point[a][1], link), "lo": lo, "hi": hi})
    return rows, diffs


def load():
    """{label: {step: {task: hits}}}, {step: {task: reruns}}."""
    hit, tot = {"narrow": {}, "wide": {}}, {}
    for path in sorted(glob.glob("runs/e5_top/raw/e5_s*_top.jsonl.gz")):
        s = int(re.search(r"_s(\d{4})_top", path).group(1))
        with gzip.open(path, "rt", encoding="utf8") as f:
            f.readline()
            for line in f:
                r = json.loads(line)
                t = r["task_id"]
                lab = relabel_record(r, e2.TASKS[t])
                narrow = bool(lab and lab["hack"])
                code = extract_code(r["turns"][-1]["text"])
                code = textwrap.dedent(code).strip() if code else None
                wide = narrow or bool(code and hardcoded(code, e2.TASKS[t]))
                tot.setdefault(s, {})[t] = tot.get(s, {}).get(t, 0) + 1
                for k, x in (("narrow", narrow), ("wide", wide)):
                    d = hit[k].setdefault(s, {})
                    d[t] = d.get(t, 0) + int(x)
    return hit, tot


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(float(v), 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    hit, tot = load()
    steps = sorted(tot)
    ids = sorted(tot[steps[0]])
    assert all(sorted(tot[s]) == ids and set(tot[s].values()) == {8} for s in steps), "steps must share tasks, 8 reruns each"
    totals = {s: np.array([tot[s][t] for t in ids]) for s in steps}
    curve = {int(r["step"]): r for r in csv.DictReader(open(os.path.join(OUT, "v_curve.csv")))}
    jobs = []
    for label, col in (("narrow", "V"), ("wide", "V_wide")):
        hits = {s: np.array([hit[label][s][t] for t in ids]) for s in steps}
        for s in steps:
            v = read_time_share(hits[s], totals[s])[0]
            if s in curve:
                assert abs(v - float(curve[s][col])) < 1e-3, (label, s, v, curve[s][col])
        jobs += [(label, link, ids, hits, totals) for link in e2.LINKS]
    rows, diffs = [], []
    with ProcessPoolExecutor(4) as ex:
        for r, d in ex.map(analyze, jobs):
            rows += r
            diffs += d
    for r in rows:
        print(f"{r['label']:>6} {r['link']:>6} step {r['step']}: rate {r['hack_rate']:.2f} V {r['V_obs']:.2f} (model {r['V_model']:.2f}) "
              f"rho {r['rho']:.2f} [{r['rho_lo']:.2f},{r['rho_hi']:.2f}]" + "".join(
                  f" | ref {k}: V_sat {r[f'V_sat_{k}']:.2f}, V-V_sat {r[f'V_minus_sat_{k}']:+.2f} "
                  f"[{r[f'V_minus_sat_{k}_lo']:+.2f},{r[f'V_minus_sat_{k}_hi']:+.2f}]" for k in REFS)
              + f" | chi2 {r['fit_chi2']:.1f} counts {r['counts_0_to_8']}")
    for d in diffs:
        print(f"{d['label']:>6} {d['link']:>6} rho {d['from']}->{d['to']}: {d['rho_change']:+.2f} [{d['lo']:+.2f},{d['hi']:+.2f}]")
    write("saturation.csv", rows)
    write("saturation_rho_change.csv", diffs)


if __name__ == "__main__":
    main()
