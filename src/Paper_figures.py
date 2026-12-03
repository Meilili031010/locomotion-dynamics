"""
Paper figures from saved results (no simulation). Needs numpy + matplotlib.
    python Paper_figures.py        -> paper/figs/*.pdf and *.png
Inputs: results/study/{pivot,finalists,roa}.jsonl, results/study/alignment.npz
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "study"
FIG = ROOT / "paper" / "figs"
FIG.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e4e3dd"
# Raibert is the reference (neutral gray); the two VPP variants take categorical slots 1-2
CTRL = {
    "raibert_k0.17": ("Raibert", "#8a8984", "o"),
    "limb_foot_f0.2,0.5_h0.07,0.2_w0": ("VPP", "#eb6834", "s"),
    "limb_both_f0.2,0.5_h0.07,0.2_w0.0001": ("VPP + MPC", "#2a78d6", "^"),
}
ALIGN_KEYS = {"raibert": "raibert_k0.17", "vpp": "limb_foot_f0.2,0.5_h0.07,0.2_w0",
              "vpp_mpc": "limb_both_f0.2,0.5_h0.07,0.2_w0.0001"}
D_IN = [-0.04, 0.0, 0.04, 0.08]     # per-leg pivot offset toward the body center [m]
H_HIP = [0.0, 0.1, 0.2, 0.35, 0.5]  # per-leg pivot height above the hip point [m]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif"})


def load(name):
    return {r["name"]: r for r in map(json.loads, (RES / f"{name}.jsonl").read_text().splitlines())}


def style(ax, grid_axis="both"):
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. grid: fixed VPP grid search
# --------------------------------------------------------------------------
def fig_grid():
    """Fore-limb grid (hind at the dog mean) and hind-limb grid (fore at the dog mean)."""
    FD, FH = [0.0, 0.1, 0.2, 0.3], [0.0, 0.25, 0.5, 0.75, 1.0]
    HD, HH = [0.0, 0.05, 0.1, 0.2], [-0.1, 0.0, 0.1, 0.2, 0.3]
    bio = {"d_fore": 0.2, "h_fore": 0.5, "d_hind": 0.07, "h_hind": 0.2}
    cols = [("limb_fore", "limb_foot", 0.0, "fore VPP, VPP"), ("limb_fore", "limb_both", 1e-4, "fore VPP, VPP + MPC"),
            ("limb_hind", "limb_foot", 0.0, "hind VPP, VPP"), ("limb_hind", "limb_both", 1e-4, "hind VPP, VPP + MPC")]
    metrics = [("rho", r"Floquet $|\lambda|_{\max}$"), ("CoT", "cost of transport"),
               ("tau_thigh", "thigh $|\\tau|$ [N m]"), ("tau_calf", "knee $|\\tau|$ [N m]")]
    data = {t: load(t) for t in ("limb_fore", "limb_hind")}
    fig, axs = plt.subplots(len(metrics), 4, figsize=(9.0, 8.4))
    for r, (key, label) in enumerate(metrics):
        allv = [x[key] for t in data.values() for x in t.values() if x.get("ok")]
        lo, hi = min(allv), max(allv)
        for c, (task, tag, w, title) in enumerate(cols):
            fore = task == "limb_fore"
            D, H = (FD, FH) if fore else (HD, HH)
            ax = axs[r, c]
            M = np.full((len(H), len(D)), np.nan)
            for i, hh in enumerate(H):
                for j, d in enumerate(D):
                    v = dict(bio, **({"d_fore": d, "h_fore": hh} if fore else {"d_hind": d, "h_hind": hh}))
                    n = f"{tag}_f{v['d_fore']:g},{v['h_fore']:g}_h{v['d_hind']:g},{v['h_hind']:g}_w{w:g}"
                    rec = data[task].get(n)
                    if rec and rec.get("ok") and rec["rho"] < 1:
                        M[i, j] = rec[key]
            im = ax.imshow(M, cmap="Blues", vmin=lo, vmax=hi, aspect="auto", origin="lower")
            for i in range(len(H)):
                for j in range(len(D)):
                    v = M[i, j]
                    dark = (v - lo) / (hi - lo + 1e-12) > 0.6
                    ax.text(j, i, "×" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=6,
                            color=MUTED if np.isnan(v) else ("white" if dark else INK))
            # dog range (Andrada 2023, trot) as a box
            if fore:
                x0, x1, y0, y1 = 0.15, 0.23, 0.19, 0.89
            else:
                x0, x1, y0, y1 = 0.01, 0.18, 0.03, 0.25
            fx = lambda x: np.interp(x, D, range(len(D))); fy = lambda y: np.interp(y, H, range(len(H)))
            ax.add_patch(plt.Rectangle((fx(x0), fy(y0)), fx(x1) - fx(x0), fy(y1) - fy(y0),
                                       fill=False, ec="#eb6834", lw=1.4, ls="--"))
            ax.set_xticks(range(len(D)), [f"{d:g}" for d in D])
            ax.set_yticks(range(len(H)), [f"{h:g}" for h in H])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(colors=MUTED, length=0)
            if r == 0:
                ax.set_title(title, color=INK, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{label}\nheight [$l_0$]", color=INK)
            if r == len(metrics) - 1:
                ax.set_xlabel("offset toward body center [$l_0$]", color=INK)
        cb = fig.colorbar(im, ax=axs[r, :], fraction=0.015, pad=0.01)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=MUTED, length=0)
    fig.text(0.01, 0.0, "Dashed box: range reported for trotting dogs (Andrada et al. 2023). $l_0 = 0.25$ m. "
             "The limb not varied is at the dog mean.", color=MUTED, fontsize=7)
    save(fig, "vpp_grid")


# --------------------------------------------------------------------------
# Fig. alignment: force direction vs. pivot line
# --------------------------------------------------------------------------
def unpack(A):
    return dict(phase=A[:, 0], base=A[:, 1:4], yaw=A[:, 4], piv=A[:, 5:17].reshape(-1, 4, 3),
                c=A[:, 17:21].astype(bool), feet=A[:, 21:33].reshape(-1, 4, 3), f=A[:, 33:45].reshape(-1, 4, 3))


def fig_alignment():
    D = np.load(RES / "alignment.npz")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    bins = np.linspace(0, 0.5, 11)
    for k, key in ALIGN_KEYS.items():
        name, col, mk = CTRL[key]
        u = unpack(D[k])
        ph, ang, wts = [], [], []
        for n in range(len(u["phase"])):
            for i in np.flatnonzero(u["c"][n]):
                f = u["f"][n, i]
                if f[2] < 5:
                    continue
                line = u["piv"][n, i] - u["feet"][n, i]
                cosang = line @ f / (np.linalg.norm(line) * np.linalg.norm(f))
                ph.append(np.mod(u["phase"][n], 0.5)); ang.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
                wts.append(f[2])
        ph, ang, wts = map(np.array, (ph, ang, wts))
        idx = np.digitize(ph, bins) - 1
        mid = 0.5 * (bins[1:] + bins[:-1])
        m = [np.average(ang[idx == b], weights=wts[idx == b]) if np.any(idx == b) else np.nan for b in range(len(mid))]
        mean_all = np.average(ang, weights=wts)
        ax.plot(mid / 0.5 * 100, m, color=col, lw=2, marker=mk, ms=4, label=f"{name} (mean {mean_all:.1f}°)")
    ax.set_xlabel("stance progress [%]", color=INK)
    ax.set_ylabel("angle between GRF and its\nfoot-to-VPP line [deg]", color=INK)
    ax.legend(frameon=False, fontsize=7)
    style(ax)

    ax = axs[1]
    for k in ("raibert", "vpp_mpc"):
        name, col, mk = CTRL[ALIGN_KEYS[k]]
        u = unpack(D[k])
        n0 = int(np.argmin(np.abs(np.mod(u["phase"], 0.5) - 0.25)))   # mid-stance sample
        c, s = np.cos(u["yaw"][n0]), np.sin(u["yaw"][n0])
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        to_b = lambda p: (p - u["base"][n0]) @ Rz
        for i in np.flatnonzero(u["c"][n0]):
            p = to_b(u["feet"][n0, i]); f = u["f"][n0, i] @ Rz
            d = f / np.linalg.norm(f)
            t = np.linspace(0, 0.5, 2)
            ax.plot(p[0] + t * d[0], p[2] + t * d[2], color=col, lw=1.6, label=name if i == np.flatnonzero(u["c"][n0])[0] else None)
            ax.plot(p[0], p[2], marker=mk, color=col, ms=5)
    pv = unpack(D["vpp_mpc"])["piv"][n0]
    for i in np.flatnonzero(unpack(D["vpp_mpc"])["c"][n0]):
        q = to_b(pv[i])
        ax.plot(q[0], q[2], marker="*", color=INK, ms=10, label="VPP" if i == np.flatnonzero(unpack(D["vpp_mpc"])["c"][n0])[0] else None)
    ax.axhline(-0.25, color=GRID, lw=1)
    ax.set_xlabel("body $x$ [m]", color=INK); ax.set_ylabel("body $z$ [m]", color=INK)
    ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=7, loc="center")
    style(ax)
    fig.tight_layout()
    save(fig, "vpp_alignment")


# --------------------------------------------------------------------------
# Fig. results: Floquet, ROA, tracking, torque
# --------------------------------------------------------------------------
def fig_results():
    F, A = {**load("finalists"), **load("limb_final")}, {**load("roa"), **load("limb_roa")}
    fig = plt.figure(figsize=(7.0, 4.8))
    gs = fig.add_gridspec(2, 3)

    ax = fig.add_subplot(gs[0, 0])
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=GRID, lw=1)
    for key, (name, col, mk) in CTRL.items():
        f = F[key]["floquet"]
        ax.scatter(f["multipliers_re"], f["multipliers_im"], color=col, marker=mk, s=18, label=name, zorder=3,
                   edgecolor="white", linewidth=0.5)
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_aspect("equal")
    ax.set_title("(a) Floquet multipliers", color=INK, loc="left")
    ax.set_xlabel("Re", color=INK); ax.set_ylabel("Im", color=INK)
    style(ax)

    ax = fig.add_subplot(gs[0, 1], projection="polar")
    for key, (name, col, mk) in CTRL.items():
        r = A[key]["roa_v"]
        a = np.r_[r["angles"], r["angles"][0]]; rr = np.r_[r["radii"], r["radii"][0]]
        ax.plot(a, rr, color=col, lw=1.6, marker=mk, ms=3)
    ax.set_title("(b) ROA radius [m/s]", color=INK, loc="left", pad=16)
    ax.set_rticks([1, 2]); ax.set_rlabel_position(60)
    ax.tick_params(colors=MUTED, labelsize=6); ax.grid(color=GRID, lw=0.6)
    ax.set_xticks(np.radians([0, 90, 180, 270]), ["$+v_x$", "$+v_y$", "$-v_x$", "$-v_y$"])

    ax = fig.add_subplot(gs[0, 2])
    names = list(CTRL)
    x = np.arange(3)
    vals = [[F[k]["floquet"]["rho"], A[k]["roa_v"]["r_mean"]] for k in names]
    for i, key in enumerate(names):
        name, col, mk = CTRL[key]
        f = F[key]["floquet"]
        ax.errorbar(i, f["rho"], yerr=[[f["rho"] - f["rho_lo"]], [f["rho_hi"] - f["rho"]]], color=col, marker=mk,
                    ms=6, capsize=3, lw=1.5)
    ax.set_xticks(x, [CTRL[k][0] for k in names])
    ax.set_title(r"(c) $|\lambda|_{\max}$, 5–95% interval", color=INK, loc="left")
    style(ax, "y")

    ax = fig.add_subplot(gs[1, 0:2])
    cmds = [tuple(s["v_cmd"]) for s in F[names[0]]["sweep"]]
    lab = [f"({c[0]:g}, {c[1]:g}, {c[2]:g})" for c in cmds]
    width = 0.26
    for i, key in enumerate(names):
        name, col, mk = CTRL[key]
        e = [abs(s["vx_err"]) if s.get("ok") else np.nan for s in F[key]["sweep"]]
        xs = np.arange(len(cmds)) + (i - 1) * width
        ax.bar(xs, e, width - 0.03, color=col, label=name)
        for xx, ee in zip(xs, e):
            if np.isnan(ee):
                ax.text(xx, 0.002, "fell", rotation=90, ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.set_xticks(np.arange(len(cmds)), lab, rotation=20, ha="right")
    ax.set_ylabel("$|v_x$ error$|$ [m/s]", color=INK)
    ax.set_xlabel("command $(v_x, v_y, \\omega_z)$", color=INK)
    ax.set_title("(d) reference tracking", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
    style(ax, "y")

    ax = fig.add_subplot(gs[1, 2])
    joints = ["hip", "thigh", "calf"]
    for i, key in enumerate(names):
        name, col, mk = CTRL[key]
        no = F[key]["nominal"]
        ax.bar(np.arange(3) + (i - 1) * width, [no[f"tau_{j}"] for j in joints], width - 0.03, color=col)
    ax.set_xticks(range(3), ["hip (abd.)", "thigh", "calf"])
    ax.set_ylabel("stance mean $|\\tau|$ [N m]", color=INK)
    ax.set_title("(e) joint torque", color=INK, loc="left")
    style(ax, "y")
    fig.tight_layout()
    save(fig, "results")


# --------------------------------------------------------------------------
# Fig. search: every fixed-VPP setting that was tried, relative to Raibert
# --------------------------------------------------------------------------
FAMILIES = [
    # (group label, sub label, task(s), name prefix)
    ("Per-leg VPP, fore = hind", "foot", ("perleg",), "leg_foot_"),
    ("Per-leg VPP, fore = hind", "MPC", ("perleg",), "leg_mpc_"),
    ("Per-leg VPP, fore = hind", "foot+MPC", ("perleg",), "leg_both_"),
    ("Per-leg VPP, fore $\\neq$ hind", "foot", ("limb_fore", "limb_hind"), "limb_foot_"),
    ("Per-leg VPP, fore $\\neq$ hind", "foot+MPC", ("limb_fore", "limb_hind", "limb_refine"), "limb_both_"),
]
SEARCH_METRICS = [("rho", r"$|\lambda|_{\max}$"), ("CoT", "CoT"), ("err", "$|v_x$ err$|$"),
                  ("tau_hip", "hip $|\\tau|$"), ("tau_thigh", "thigh $|\\tau|$"), ("tau_calf", "knee $|\\tau|$")]
MARKED = {"limb_both_f0.2,0.5_h0.07,0.2_w0.0001": "dog mean",
          "leg_both_d0_h0.1_w0.0001": "best"}


def _ok(r):
    return r.get("ok") and r["rho"] < 1 and r["floquet"]["cycle_residual"] < 0.2


def fig_search():
    from matplotlib.colors import LinearSegmentedColormap
    ref = load("raibert")["raibert_k0.17"]
    ref = {**ref, "err": abs(ref["vx_err"])}
    tables = {t: load(t) for t in ("pivot", "perleg", "limb_fore", "limb_hind", "limb_refine")}
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f2f1ec", "#eb6834"])
    rows, blocks, marks = [], [], []
    for group, sub, tasks, prefix in FAMILIES:
        recs = {}
        for t in tasks:
            recs.update({n: r for n, r in tables[t].items() if n.startswith(prefix)})
        good = sorted([r for r in recs.values() if _ok(r)], key=lambda r: r["rho"])
        bad = len(recs) - len(good)
        start = len(rows)
        for r in good:
            v = {**r, "err": abs(r["vx_err"])}
            rows.append([100 * (v[k] - ref[k]) / ref[k] for k, _ in SEARCH_METRICS])
            if r["name"] in MARKED:
                marks.append((len(rows) - 1, MARKED[r["name"]]))
        rows += [[np.nan] * len(SEARCH_METRICS)] * bad
        blocks.append((group, sub, start, len(rows), len(good), len(recs)))
        rows += [[np.nan] * len(SEARCH_METRICS)] * 4                  # gap
    M = np.array(rows)

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(np.clip(M, -50, 50), cmap=cmap, vmin=-50, vmax=50, aspect="auto", interpolation="nearest")
    for g, sub, a, b, n_ok, n in blocks:
        if b > a:
            ax.add_patch(plt.Rectangle((-0.5, a + n_ok - 0.5), len(SEARCH_METRICS), b - a - n_ok,
                                       color="#d9d8d2", lw=0))
        ax.text(-0.7, (a + b) / 2, f"{sub}  ({n_ok}/{n})", ha="right", va="center", fontsize=6.5, color=INK)
    seen = set()
    for g, sub, a, b, n_ok, n in blocks:
        if g in seen:
            continue
        seen.add(g)
        bb = [x for x in blocks if x[0] == g]
        short = {"Per-leg VPP, fore = hind": "per leg, fore = hind",
                 "Per-leg VPP, fore $\\neq$ hind": "per leg, fore ≠ hind"}[g]
        y0, y1 = bb[0][2], bb[-1][3]
        ax.plot([-6.9, -6.9], [y0, y1 - 1], color=MUTED, lw=0.8, clip_on=False)
        ax.text(-7.3, (y0 + y1) / 2, short, ha="center", va="center", rotation=90, fontsize=7,
                color=INK, fontweight="bold")
    for i, lab in marks:
        ax.annotate(lab, xy=(len(SEARCH_METRICS) - 0.5, i), xytext=(len(SEARCH_METRICS) + 0.3, i),
                    fontsize=6.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    ax.set_xticks(range(len(SEARCH_METRICS)), [l for _, l in SEARCH_METRICS], rotation=45, ha="left")
    ax.xaxis.tick_top()
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=INK, length=0, labelsize=7)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.025, pad=0.02)
    cb.set_label("change vs. Raibert [%] (blue = better)", fontsize=7, color=INK)
    cb.outline.set_visible(False); cb.ax.tick_params(colors=MUTED, length=0, labelsize=6.5)

    ax = fig.add_subplot(gs[0, 1])
    style_of = {"Per-leg VPP, fore = hind": ("#eb6834", "s"),
                "Per-leg VPP, fore $\\neq$ hind": ("#2a78d6", "^")}
    for g, (col, mk) in style_of.items():
        xs, ys = [], []
        for group, sub, tasks, prefix in FAMILIES:
            if group != g:
                continue
            for t in tasks:
                for n, r in tables[t].items():
                    if n.startswith(prefix) and _ok(r):
                        xs.append(r["CoT"]); ys.append(r["rho"])
        ax.scatter(xs, ys, s=9, color=col, marker=mk, alpha=0.75, lw=0, label=g.replace("$\\neq$", "≠"))
    ax.scatter([ref["CoT"]], [ref["rho"]], s=90, marker="*", color=INK, zorder=5, label="Raibert")
    allr = {**tables["pivot"], **tables["perleg"], **tables["limb_fore"], **tables["limb_hind"], **tables["limb_refine"]}
    for n, lab in MARKED.items():
        r = allr[n]
        ax.scatter([r["CoT"]], [r["rho"]], s=60, facecolor="none", edgecolor=INK, lw=1.2, zorder=6)
        ax.annotate(lab, (r["CoT"], r["rho"]), xytext=(6, 4), textcoords="offset points", fontsize=6.5, color=INK)
    ax.axvline(ref["CoT"], color=MUTED, lw=0.8, ls="--"); ax.axhline(ref["rho"], color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(0.62, 1.05); ax.set_ylim(0.15, 0.8)
    ax.set_xlabel("cost of transport", color=INK); ax.set_ylabel(r"Floquet $|\lambda|_{\max}$", color=INK)
    ax.set_title("stable settings (lower left is better)", color=INK, loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    style(ax)
    save(fig, "vpp_search")


# --------------------------------------------------------------------------
# Fig. GRF fan (as in Andrada et al. 2023, Fig. 2): actual contact forces
# --------------------------------------------------------------------------
def _stances(c, min_len=60):
    """(start, end) of complete stance phases; touches shorter than min_len samples are dropped."""
    d = np.diff(c.astype(int))
    on, off = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
    out = [(a, off[off > a][0]) for a in on if np.any(off > a)]
    return [(a, b) for a, b in out if b - a >= min_len]


def _fit_point(P, Fv, w):
    """Least-squares point closest to all force lines (2-D)."""
    A, b = np.zeros((2, 2)), np.zeros(2)
    for p, f, wk in zip(P, Fv, w):
        n = f / np.linalg.norm(f)
        Q = np.eye(2) - np.outer(n, n)
        A += wk * Q; b += wk * Q @ p
    return np.linalg.solve(A, b)


def fig_forces():
    D = np.load(RES / "forces.npz")
    BW = float(D["mass"]) * 9.81
    L0, SC = 0.25, 0.32                      # leg length; arrow length per body weight [m]
    panels = [("raibert", "Raibert"), ("best", "VPP + MPC (best of search)")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    legs = [(0, "fore (FL)", "#d9483b"), (2, "hind (RL)", "#2a78d6")]
    report = {}
    for ax, (key, title) in zip(axs, panels):
        A = D[key]
        base, R = A[:, 1:4], A[:, 4:13].reshape(-1, 3, 3)
        F, P = A[:, 13:25].reshape(-1, 4, 3), A[:, 25:37].reshape(-1, 4, 3)
        thigh, knee, foot = (A[:, 37:49].reshape(-1, 4, 3), A[:, 49:61].reshape(-1, 4, 3),
                             A[:, 61:73].reshape(-1, 4, 3))
        to_b = lambda v, n: R[n].T @ v
        ins = {}
        for i, lab, col in legs:
            st = _stances(F[:, i, 2] > 5.0)
            # all stances: fitted convergence point + vertical GRF curves
            Pall, Fall, Wall = [], [], []
            curves = []
            for a, b in st:
                for n in range(a, b):
                    pb = to_b(P[n, i] - base[n], n); fb = to_b(F[n, i], n)
                    Pall.append(pb[[0, 2]]); Fall.append(fb[[0, 2]]); Wall.append(np.linalg.norm(fb))
                curves.append(F[a:b, i, 2] / BW)
            c_fit = _fit_point(np.array(Pall), np.array(Fall), np.array(Wall))
            # one stance drawn as a fan
            a, b = st[0]
            idx = np.linspace(a, b - 1, 12).astype(int)
            for n in idx:
                pb = to_b(P[n, i] - base[n], n); fb = to_b(F[n, i], n) / BW * SC
                ax.annotate("", xy=(pb[0] + fb[0], pb[2] + fb[2]), xytext=(pb[0], pb[2]),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, mutation_scale=6))
            p0 = to_b(P[a, i] - base[a], a); p1 = to_b(P[b - 1, i] - base[b - 1], b - 1)
            ax.plot(p0[0], p0[2], "o", color="#1baf7a", ms=4, zorder=6)
            ax.plot(p1[0], p1[2], "o", color="#d9483b", ms=4, zorder=6, mec="white")
            # leg at mid-stance
            n = (a + b) // 2
            pts = np.array([to_b(thigh[n, i] - base[n], n), to_b(knee[n, i] - base[n], n),
                            to_b(foot[n, i] - base[n], n)])
            ax.plot(pts[:, 0], pts[:, 2], color="#b9b8b1", lw=3, solid_capstyle="round", zorder=1)
            ax.plot(pts[0, 0], pts[0, 2], "o", ms=5, mfc="white", mec=MUTED, zorder=2)
            joint = pts[0]
            report[(key, lab)] = ((c_fit[0] - joint[0]) / L0, (c_fit[1] - joint[2]) / L0)
            if -0.3 < c_fit[1] < 0.5:
                ax.plot(c_fit[0], c_fit[1], marker="*", color="#f2a900", ms=12, mec=INK, mew=0.6, zorder=7)
            else:
                dz = report[(key, lab)][1]
                ax.annotate(f"lines meet {abs(dz):.2f} $l_0$\n{'below' if dz < 0 else 'above'} the joint",
                            xy=(joint[0], -0.29 if dz < 0 else 0.49), xytext=(joint[0] - 0.02, 0.17),
                            fontsize=6.5, color=INK, ha="center",
                            arrowprops=dict(arrowstyle="->", color=INK, lw=0.7))
            tgt = D[key + "_pivots_b"][i]
            if not np.isnan(tgt).any():
                ax.plot(tgt[0], tgt[2], marker="*", ms=12, mfc="none", mec=INK, mew=0.8, zorder=7)
            ins[lab] = (curves, col)
        ax.add_patch(plt.Rectangle((-0.26, -0.045), 0.52, 0.1, color="#e9e8e3", zorder=0))
        ax.axhline(-0.27, color=GRID, lw=1)
        ax.set_xlim(-0.45, 0.45); ax.set_ylim(-0.3, 0.5); ax.set_aspect("equal")
        ax.set_xlabel("body $x$ [m]", color=INK)
        if key == "raibert":
            ax.set_ylabel("body $z$ [m]", color=INK)
        ax.set_title(title, color=INK, loc="left", fontsize=8.5)
        style(ax)
        for j, (lab, (curves, col)) in enumerate(ins.items()):
            ia = ax.inset_axes([0.58 if j == 0 else 0.10, 0.74, 0.30, 0.22])
            for cv in curves:
                ia.plot(np.linspace(0, 100, len(cv)), cv, color=col, lw=0.8, alpha=0.8)
            ia.set_ylim(0, 1.0); ia.set_xticks([0, 100], ["TD", "TO"]); ia.set_yticks([0, 0.5, 1])
            ia.tick_params(labelsize=5.5, colors=MUTED, length=0)
            ia.set_title("GRF$_z$ [BW] " + lab.split()[0], fontsize=6, color=INK, pad=1)
            for sp in ia.spines.values():
                sp.set_color(col); sp.set_linewidth(0.8)
    fig.text(0.01, -0.02, "Arrows: actual GRF on the left legs over one stance (12 samples, 0.32 m per body weight). "
             "Green/red dot: touchdown/liftoff. Filled star: point closest to all force lines (4 strides). "
             "Open star: target VPP.", fontsize=6.5, color=MUTED, wrap=True)
    fig.tight_layout()
    save(fig, "grf_fan")
    for k, v in report.items():
        print(k, "fitted convergence point relative to joint [l0]: dx=%.2f dz=%.2f" % v)


if __name__ == "__main__":
    fig_grid()
    fig_alignment()
    fig_results()
    fig_search()
    fig_forces()
    print("saved to", FIG)
