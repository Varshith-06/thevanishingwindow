"""Saturation control figure: observed V against V if only the hack rate had moved, and the latent correlation rho."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
OBS, SAT = "#2a78d6", "#9a9890"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

vrows = {int(r["adapter"]): r for r in csv.DictReader(open("results/e2_top/v_curve.csv"))}
srows = {int(r["adapter"]): r for r in csv.DictReader(open("results/e2_top/saturation.csv")) if r["link"] == "probit"}
adapters = sorted(srows)
g = lambda rows, k: [float(rows[a][k]) for a in adapters]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), facecolor=SURFACE)


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(adapters)
    ax.set_xlim(min(adapters) - 4, max(adapters) + 4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Adapter step")


ax = axes[0]
style(ax, "V observed vs. saturation alone")
ax.fill_between(adapters, g(srows, "V_sat_lo"), g(srows, "V_sat_hi"), color=SAT, alpha=0.2, lw=0)
ax.plot(adapters, g(srows, "V_sat"), color=SAT, lw=2, ls="--")
ax.vlines(adapters, g(vrows, "V_lo"), g(vrows, "V_hi"), color=OBS, lw=2)
ax.plot(adapters, g(vrows, "V"), color=OBS, lw=2)
ax.scatter(adapters, g(vrows, "V"), s=40, color=OBS, zorder=3, edgecolors=SURFACE, linewidths=1.5)
ax.text(adapters[-1], float(srows[adapters[-1]]["V_sat"]) + 0.08, "if only the\nhack rate moved", ha="right", fontsize=8, color=MUTED)
ax.text(adapters[-1], float(vrows[adapters[-1]]["V"]) + 0.1, "observed", ha="right", fontsize=8, color=OBS)

ax = axes[1]
style(ax, "Latent task correlation ρ (probit)")
ax.vlines(adapters, g(srows, "rho_lo"), g(srows, "rho_hi"), color=INK, lw=2)
ax.plot(adapters, g(srows, "rho"), color=INK, lw=2)
ax.scatter(adapters, g(srows, "rho"), s=40, color=INK, zorder=3, edgecolors=SURFACE, linewidths=1.5)

fig.suptitle("Saturation does not explain the fall in V: the task's hold weakens on the latent scale too", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.01, "Probit random-intercept fit per checkpoint, 100 tasks x 8 reruns. 95% task-bootstrap CIs.\n"
         "Saturation-only curve keeps the pre-onset latent spread (adapters 20-40 pooled) and moves only the mean.", fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.08, 1, 0.93))
fig.savefig("results/e2_saturation.png", dpi=160, facecolor=SURFACE)
print("saved results/e2_saturation.png")
