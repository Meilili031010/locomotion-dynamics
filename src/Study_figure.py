"""Summary figure of results/study. Needs only numpy + matplotlib:  python Study_figure.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "study"
INK, MUTED, GRID, BLUE = "#2b2b29", "#6b6a63", "#e4e3dd", "#2a78d6"
ROWS = [
    ("Raibert / LIPM", [("raibert_k0.03", "Raibert k=0.03"), ("raibert_k0.09", "Raibert k=0.09 (reference)"),
                        ("raibert_k0.17", "Raibert k=0.17"), ("lipm_sqrt(h/g)", "LIPM k=sqrt(h/g)")]),
    ("Fixed pivot", [("pivot_footL_cx0_ka-1_w0", "below ground, foot only"), ("pivot_footL_cx0_ka4_w0", "above CoM, foot only"),
                     ("pivot_bothL_cx0_ka4_w0.0001", "above CoM, foot + MPC"),
                     ("pivot_both_cx0_ka-1_w0.0001", "below ground, foot + MPC *")]),
    ("MLE", [("mle_gauss_mpc_ka0.5_w0.0001_sd0.03", "Gaussian, MPC"), ("mle_gauss_bothL_ka1_w0.0001_sd0.03", "Gaussian, foot + MPC"),
             ("mle_osc_mpc_ka0.5_w0.0001_sd0.03", "oscillating, MPC"), ("mle_osc_bothL_ka2_w0.0001_sd0.03", "oscillating, foot + MPC")]),
    ("EM with MPC", [("em_gauss_mpc_ka0.5_w0.0001_sd0.03", "Gaussian, MPC"), ("em_osc_mpc_ka0.5_w0.0001_sd0.03", "oscillating, MPC"),
                     ("em_osc_bothL_ka0.5_w0.0001_sd0.03", "oscillating, foot + MPC")]),
]


def load(n):
    return {r["name"]: r for r in map(json.loads, (OUT / f"{n}.jsonl").read_text().splitlines())}


F, A = load("finalists"), load("roa")
labels, y, recs, heads = [], [], [], []
pos = 0
for head, items in ROWS:
    heads.append((pos, head))
    pos += 1
    for key, lab in items:
        s = [x for x in F[key]["sweep"] if x.get("ok")]
        recs.append(dict(rho=F[key]["floquet"]["rho"], lo=F[key]["floquet"]["rho_lo"], hi=F[key]["floquet"]["rho_hi"],
                         cot=F[key]["nominal"]["CoT"], err=np.mean([abs(x["vx_err"]) for x in s]),
                         rv=A[key]["roa_v"]["r_mean"], rw=A[key]["roa_w"]["r_mean"], bad=F[key]["floquet"]["fit_r2"] < 0.8,
                         falls=len(F[key]["sweep"]) - len(s), ref=key == "raibert_k0.09"))
        labels.append(lab); y.append(pos); pos += 1
    pos += 0.5
y = np.array(y)
P = [("rho", "Floquet |λ|max"), ("cot", "Cost of transport at 0.5 m/s"),
     ("err", "Mean |vx error|, sweep [m/s]"), ("rv", "ROA, velocity push [m/s]"), ("rw", "ROA, angular push [rad/s]")]
fig, axs = plt.subplots(1, 5, figsize=(15.5, 7.2), sharey=True)
ref = next(r for r in recs if r["ref"])
for ax, (key, title) in zip(axs, P):
    v = np.array([r[key] for r in recs])
    ax.axvline(ref[key], color=MUTED, lw=1, ls="--", zorder=1)
    if key == "rho":
        ax.hlines(y, [r["lo"] for r in recs], [r["hi"] for r in recs], color=BLUE, lw=2, zorder=2)
    for yi, x, r in zip(y, v, recs):
        ax.scatter(x, yi, s=46, zorder=3, facecolor="white" if r["bad"] and key == "rho" else BLUE,
                   edgecolor=BLUE if r["bad"] and key == "rho" else "white", linewidth=1.2)
        if key == "err" and r["falls"]:
            ax.annotate(f"fell in {r['falls']} of 6 cmds", (x, yi), xytext=(7, -3), textcoords="offset points", fontsize=7.5, color=MUTED)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left", wrap=True)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
    for name, sp in ax.spines.items():
        sp.set_visible(name == "bottom"); sp.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
axs[0].set_yticks(y, labels, fontsize=8.5, color=INK)
for p, h in heads:
    axs[0].text(-0.02, p, h, transform=axs[0].get_yaxis_transform(), ha="right", va="center", fontsize=9.5, fontweight="bold", color=INK)
axs[0].set_ylim(pos, -0.8)
fig.text(0.01, 0.012, "Dashed line: Raibert k=0.09. Bars on Floquet: 5–95% bootstrap interval. * Hollow point: poor fit (R² = 0.40), not reliable.",
         fontsize=8.5, color=MUTED)
fig.suptitle("Go2 trot, foot placement and pivot methods", x=0.01, ha="left", fontsize=13, color=INK)
fig.tight_layout(rect=(0, 0.035, 1, 0.96))
fig.savefig(OUT / "summary.png", dpi=150, facecolor="white")
