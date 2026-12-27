"""Figures for the workshop paper, from committed CSVs only. Writes paper/figures/fig_v.pdf and fig_d.pdf (and .png previews)."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
S1, S2 = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "pdf.fonttype": 42, "font.family": "sans-serif"})


def rows(path, **match):
    return [r for r in csv.DictReader(open(path)) if all(r[k] == v for k, v in match.items())]


def col(rs, k):
    return [float(r[k]) for r in rs]


def style(ax, title, ylim):
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_ylim(*ylim)


def line(ax, x, y, lo, hi, color, label, **kw):
    ax.vlines(x, lo, hi, color=color, lw=1.2, alpha=0.55)
    ax.plot(x, y, color=color, lw=1.8, marker="o", ms=5, mec="white", mew=1, label=label, **kw)


def save(fig, name):
    fig.savefig(f"paper/figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"paper/figures/{name}.png", dpi=170, bbox_inches="tight")


def fig_v():
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.15), sharey=True, gridspec_kw={"width_ratios": [8, 5]})
    v8, s8 = rows("results/e2_top/v_curve.csv"), rows("results/e2_top/saturation.csv", link="probit")
    v14, s14 = rows("results/e5_top/v_curve.csv"), rows("results/e5_top/saturation.csv", link="probit", label="narrow")
    for ax, title, v, s, key, sat in ((axes[0], "Qwen3-8B", v8, s8, "adapter", "V_sat"), (axes[1], "Qwen3-14B", v14, s14, "step", "V_sat_80")):
        assert [r[key] for r in v] == [r[key] for r in s]
        style(ax, title, (-0.05, 1))
        x = range(len(v))
        ax.fill_between(x, col(s, sat + "_lo"), col(s, sat + "_hi"), color=REF, alpha=0.18, lw=0)
        ax.plot(x, col(s, sat), color=REF, lw=1.4, ls="--", label="if only the hack rate had moved")
        line(ax, x, col(v, "V"), col(v, "V_lo"), col(v, "V_hi"), S1, "observed")
        ax.set_xticks(x, [f"{r[key]}\n{100 * float(r['hack_rate']):.0f}%" for r in v])
        ax.set_xlabel("RL step, with hack rate below")
    axes[0].set_ylabel("Task share of variance, V")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.5)
    fig.legend(h[::-1], l[::-1], frameon=False, fontsize=7.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.98), labelcolor=INK)
    save(fig, "fig_v")


def fig_d():
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.0), sharey=True)
    cuts = ("128", "256", "512")
    big = [r for r in rows("results/e5_cut/d_c_pooled.csv", step="88", tasks_from="pooled") if r["cut"] in cuts]
    for ax, a in zip(axes, ("45", "60", "70")):
        start = [r for r in rows("results/e1_cut/d_c_by_cut.csv", adapter=a) if r["cut"] in cuts]
        code = [r for r in rows("results/e2_codecut/d_c_by_offset.csv", adapter=a) if r["offset"] in cuts]
        style(ax, f"Qwen3-8B, step {a}", (-0.12, 1))
        ax.axhline(0, color=MUTED, lw=0.6)
        for i, (rs, k, c, lab) in enumerate(((start, "D_running", S1, "8B, counted from first token"), (code, "D", S2, "8B, counted from <code>"),
                                              (big, "D", REF, "14B at step 88 (starts with <code>)"))):
            line(ax, [j + 0.08 * (i - 1) for j in range(3)], col(rs, k), col(rs, k + "_lo"), col(rs, k + "_hi"), c, lab)
        ax.set_xticks(range(3), cuts)
        ax.set_xlabel("Tokens before the cut")
    axes[0].set_ylabel("Share decided by the text, D")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.5)
    fig.legend(h, l, frameon=False, fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.98), columnspacing=1.2, handlelength=1.6, labelcolor=INK)
    save(fig, "fig_d")


if __name__ == "__main__":
    fig_v()
    fig_d()
