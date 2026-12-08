"""Figure of the VPP position sweep (Paper_sweep.py): net horizontal GRF impulse
and force alignment of each limb vs. the horizontal VPP offset d of that limb,
one line per VPP height h. Output: paper/figs/vpp_sweep.{pdf,png}"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results/study/paper_sweep.json").read_text())
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
# dog trot VPP (Andrada et al. 2023), in l0, d toward the body center
DOG = {"fore": (0.15, 0.23), "hind": (0.01, 0.18)}


def main(ctrl="vpp_mpc"):
    H = sorted({r["h"] for r in R})
    cmap = plt.get_cmap("Blues")
    col = {h: cmap(0.35 + 0.6 * i / (len(H) - 1)) for i, h in enumerate(H)}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 3.9), sharex=True)
    for j, limb in enumerate(("fore", "hind")):
        for h in H:
            rs = sorted([r for r in R if r["ctrl"] == ctrl and r["limb"] == limb and r["h"] == h and r["ok"]],
                        key=lambda r: r["d"])
            d = [r["d"] for r in rs]
            axs[0, j].plot(d, [r[limb]["Jnet"] for r in rs], "-o", ms=2.5, lw=1.2, color=col[h],
                           label=f"$h={h:g}\\,l_0$")
            axs[1, j].plot(d, [r[limb]["angle"] for r in rs], "-o", ms=2.5, lw=1.2, color=col[h])
        for ax in axs[:, j]:
            ax.axvspan(*DOG[limb], color="0.9", lw=0, zorder=0)
            ax.axvline(0, color="k", ls=":", lw=0.8)
            ax.grid(lw=0.3)
        axs[0, j].axhline(0, color="k", lw=0.6)
        axs[0, j].set_title({"fore": "fore limb (VPP behind shoulder $\\rightarrow$)",
                             "hind": "hind limb (VPP ahead of hip $\\rightarrow$)"}[limb], fontsize=8)
        axs[0, j].text(0.98, 0.04, "braking", transform=axs[0, j].transAxes, ha="right", fontsize=7, color="0.35")
        axs[0, j].text(0.98, 0.94, "propulsion", transform=axs[0, j].transAxes, ha="right", va="top",
                       fontsize=7, color="0.35")
        axs[1, j].set_xlabel("horizontal VPP offset toward the body center $d$ [$l_0$]")
    axs[0, 0].set_ylabel("net horizontal\nimpulse [N s]")
    axs[1, 0].set_ylabel("GRF-VPP angle [deg]")
    for j, limb in enumerate(("fore", "hind")):                # paper setting d = 0, h = 0.4 l0
        r = next(r for r in R if r["ctrl"] == ctrl and r["limb"] == limb and r["d"] == 0 and r["h"] == 0.4)
        for i, key in enumerate(("Jnet", "angle")):
            axs[i, j].plot(0, r[limb][key], "o", ms=7, mfc="none", mec="k", mew=1.0,
                           label="paper setting" if i == j == 0 else None)
    axs[0, 1].text(sum(DOG["hind"]) / 2, axs[0, 1].get_ylim()[0] * 0.85, "dog", ha="center", fontsize=6.5)
    axs[0, 0].text(sum(DOG["fore"]) / 2, axs[0, 0].get_ylim()[0] * 0.85, "dog", ha="center", fontsize=6.5)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=len(H) + 1, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    name = "vpp_sweep" if ctrl == "vpp_mpc" else f"vpp_sweep_{ctrl}"
    fig.savefig(ROOT / f"paper/figs/{name}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / f"paper/figs/{name}.png", dpi=200, bbox_inches="tight", facecolor="white")


def stab(ctrl="vpp_mpc"):
    """Largest Floquet multiplier and forward-velocity tracking vs. VPP position (Paper_sweep.py stab)."""
    RS = json.loads((ROOT / "results/study/paper_sweep_stab.json").read_text())
    H = sorted({r["h"] for r in RS})
    cmap = plt.get_cmap("Blues")
    col = {h: cmap(0.35 + 0.6 * i / (len(H) - 1)) for i, h in enumerate(H)}
    rows = (("$|\\lambda|_{\\max}$", lambda r: r["floquet"]["rho"] if r.get("floquet", {}).get("ok") else np.nan),
            ("mean $\\dot x$ error [m/s]", lambda r: r["vx_err"]),
            ("RMS $\\dot x$ error [m/s]", lambda r: r["vx_rms"]))
    fig, axs = plt.subplots(len(rows), 2, figsize=(7.2, 5.2), sharex=True, sharey="row")
    for j, limb in enumerate(("fore", "hind")):
        for h in H:
            rs = sorted([r for r in RS if r["ctrl"] == ctrl and r["limb"] == limb and r["h"] == h and r["ok"]],
                        key=lambda r: r["d"])
            for i, (_, fn) in enumerate(rows):
                axs[i, j].plot([r["d"] for r in rs], [fn(r) for r in rs], "-o", ms=2.5, lw=1.2, color=col[h],
                               label=f"$h={h:g}\\,l_0$" if i == 0 else None)
        r0 = next(r for r in RS if r["ctrl"] == ctrl and r["limb"] == limb and r["d"] == 0 and r["h"] == 0.4)
        for i, (_, fn) in enumerate(rows):
            ax = axs[i, j]
            ax.plot(0, fn(r0), "o", ms=7, mfc="none", mec="k", mew=1.0,
                    label="paper setting" if i == j == 0 else None)
            ax.axvspan(*DOG[limb], color="0.9", lw=0, zorder=0)
            ax.axvline(0, color="k", ls=":", lw=0.8)
            ax.grid(lw=0.3)
        axs[0, j].set_title({"fore": "fore limb (VPP behind shoulder $\\rightarrow$)",
                             "hind": "hind limb (VPP ahead of hip $\\rightarrow$)"}[limb], fontsize=8)
        axs[-1, j].set_xlabel("horizontal VPP offset toward the body center $d$ [$l_0$]")
    for i, (lab, _) in enumerate(rows):
        axs[i, 0].set_ylabel(lab)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=len(H) + 1, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    name = "vpp_sweep_stab" if ctrl == "vpp_mpc" else f"vpp_sweep_stab_{ctrl}"
    fig.savefig(ROOT / f"paper/figs/{name}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / f"paper/figs/{name}.png", dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main("vpp_mpc")
    main("vpp")
    if (ROOT / "results/study/paper_sweep_stab.json").exists():
        stab("vpp_mpc")
        stab("vpp")
