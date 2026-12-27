"""The LeetCode cut analysis must recover a known D from simulated reruns. Run: python tests/test_e7_cuts.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import e7_lc_cuts as e7


def simulate(d_true, n_tasks=300, k=8, m=4, seed=0):
    """Each rerun's prefix fixes its own hack chance q = p +- sqrt(d p (1-p)), so D is d_true for p = 0.5."""
    rng, top, conts = np.random.default_rng(seed), [], []
    q = 0.5 + rng.choice([-1, 1], (n_tasks, k)) * np.sqrt(d_true) * 0.5
    for t in range(n_tasks):
        for b in range(k):
            y = bool(rng.random() < q[t, b])
            top.append({"task_id": t, "rerun": b, "hack": y, "turns": [{"ids": list(range(200)), "text": "x" * 900 + "def run_tests" + "y" * 87}]})
    plan, mixed = e7.make_plan(top, n_tasks, 4)
    for p in plan:
        for b in p["reruns"]:
            conts += [{"task_id": p["task_id"], "rerun": b, "done": True, "hack": bool(rng.random() < q[p["task_id"], b]),
                       "origin": {"rerun": b, "cut": 0, "at": 10, "cont": c}} for c in range(m)]
    return top, {"cuts_from": "code", "cuts": [0], "k_prime": m}, conts, plan, mixed


def test_recovers_d():
    for d in (0.0, 0.3, 0.7):
        top, meta, conts, _, _ = simulate(d)
        r = e7.at_cut(e7.analyse(1, top, meta, conts)[0])
        assert abs(r["D"] - d) < 0.08 and abs(r["D_prehack"] - d) < 0.08, (d, r)
        assert (r["D_p"] < 0.01) == (d > 0), r


def test_hack_token_and_plan():
    top, _, _, plan, mixed = simulate(0.3, n_tasks=60)
    hacked = next(r for r in top if r["hack"])
    assert e7.hack_token(hacked) == 180 and e7.hack_token(next(r for r in top if not r["hack"])) is None
    assert len(plan) == mixed and all(len(set(p["reruns"])) == 4 for p in plan)


def test_prehack_drops_later_cuts():
    top, meta, conts, _, _ = simulate(0.3, n_tasks=60)
    for c in conts:
        c["origin"]["at"] = 190
    r = e7.at_cut(e7.analyse(1, top, meta, conts)[0])
    assert r["reruns_prehack"] < r["reruns"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok  ", name)
