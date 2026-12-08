"""
Result figures and tables of the paper, from results/study/paper_runs.npz
(Paper_runs.py) and results/study/paper_floquet.json. No simulation. Needs matplotlib.
    python Paper_results.py
Figures: paper/figs/{vpp_fan,tracking,push}.pdf/png
Tables:  printed, and results/study/paper_tables.json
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
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "font.family": "serif",
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})

KEYS = ["raibert", "vpp", "vpp_mpc"]
NAMES = {"raibert": "Raibert", "vpp": "VPP", "vpp_mpc": "VPP+MPC"}
LINE = {"raibert": "C0", "vpp": "C1", "vpp_mpc": "C2"}       # one color per controller, in every figure
FORE, HIND = "#c0392b", "#2166ac"                            # limb colors in the force figures
L0, T, DT, VX_D, Z_D = 0.25, 0.5, 0.002, 0.5, 0.27
SPEC = [("t", 1), ("phase", 1), ("x", 13), ("base", 3), ("F", 12), ("P", 12), ("Fp", 12), ("con", 4),
        ("tau", 12), ("qd", 12), ("thigh", 12), ("knee", 12), ("foot", 12), ("vpp", 12), ("push", 1)]
FORE_LEGS, HIND_LEGS = (0, 1), (2, 3)
DIAG = {0: 3, 1: 2}                                          # diagonal hind leg of each fore leg


def load_runs():
    D = np.load(RES / "paper_runs.npz")
    runs = {}
    for k in KEYS:
        A, c, i = D[k], {}, 0
        for name, n in SPEC:
            c[name] = A[:, i] if n == 1 else A[:, i:i + n]
            if n == 12:
                c[name] = c[name].reshape(-1, 4, 3)
            i += n
        assert i == A.shape[1]
        c["tpush"] = float(D[k + "_tpush"])
        yaw = c["x"][:, 5]
        c["hx"] = np.stack([np.cos(yaw), np.sin(yaw), 0 * yaw], 1)     # heading direction
        c["hy"] = np.stack([-np.sin(yaw), np.cos(yaw), 0 * yaw], 1)
        runs[k] = c
    return runs, D


def sag(c, v, n):
    """Sagittal coordinates of world point(s) v at sample n: (forward of the base, height)."""
    d = v - c["base"][n]
    return np.array([d @ c["hx"][n], v[2]]) if v.ndim == 1 else np.stack([d @ c["hx"][n], v[:, 2]], 1)


def sag_f(c, f, n):
    return np.array([f @ c["hx"][n], f[2]])


def stances(fz, lo=5.0, min_len=40):
    on = fz > lo
    d = np.diff(on.astype(int))
    a, b = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
    out = [(s, b[b > s][0]) for s in a if np.any(b > s)]
    return [(s, e) for s, e in out if e - s >= min_len]


def fit_point(P, F, w):
    """Point closest to all force lines (least squares, 2-D)."""
    A, b = np.zeros((2, 2)), np.zeros(2)
    for p, f, wk in zip(P, F, w):
        n = f / np.linalg.norm(f)
        Q = np.eye(2) - np.outer(n, n)
        A += wk * Q
        b += wk * Q @ p
    return np.linalg.solve(A, b)


# --------------------------------------------------------------------------
# drawing the stance pair in the sagittal plane, as in Andrada et al. (2023), Fig. 2
# --------------------------------------------------------------------------
def draw_pair(ax, c, fore, a, b, BW, n_arrows=14, scale=0.3, ext=0.55, fit=True, robot=True, label=True):
    """GRF arrows of fore leg `fore` and its diagonal hind leg over the stance (a, b)."""
    hind = DIAG[fore]
    m = (a + b) // 2
    if robot:
        sh, hp = sag(c, c["thigh"][m, fore], m), sag(c, c["thigh"][m, hind], m)
        ax.plot([hp[0] - 0.04, sh[0] + 0.04], [hp[1], sh[1]], color="0.55", lw=6, solid_capstyle="round", zorder=1)
        for i in (fore, hind):
            pts = np.array([sag(c, c["thigh"][m, i], m), sag(c, c["knee"][m, i], m), sag(c, c["foot"][m, i], m)])
            ax.plot(pts[:, 0], pts[:, 1], color="0.7", lw=2.5, solid_capstyle="round", zorder=1)
            ax.plot(*pts[0], "o", ms=3.5, mfc="white", mec="0.4", mew=0.8, zorder=2)
    out = {}
    for i, col in ((fore, FORE), (hind, HIND)):
        fz = c["F"][a:b, i, 2]
        good = np.flatnonzero(fz > 5.0) + a
        idx = good[np.linspace(0, len(good) - 1, n_arrows).astype(int)]
        for n in idx:
            p = sag(c, c["P"][n, i], n)
            p[1] = 0.0                                      # contact point on the ground line
            f = sag_f(c, c["F"][n, i], n)
            u = f / np.linalg.norm(f)
            ax.plot([p[0], p[0] + ext * u[0] / u[1]], [0, ext], color=col, lw=0.35, alpha=0.35, zorder=2)
            q = p + f / BW * scale
            ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9,
                                                            mutation_scale=5, shrinkA=0, shrinkB=0), zorder=3)
        v = sag(c, c["vpp"][m, i], m)
        ax.plot(*v, "o", ms=5.5, mfc="white", mec="k", mew=1.0, zorder=5)
        if fit:
            Pp = np.array([sag(c, c["P"][n, i], n) for n in good]); Pp[:, 1] = 0
            Ff = np.array([sag_f(c, c["F"][n, i], n) for n in good])
            cp = fit_point(Pp, Ff, np.linalg.norm(Ff, axis=1))
            out[i] = cp
            if -0.02 < cp[1] < ext:
                ax.plot(*cp, "o", ms=4, color=col, mec="k", mew=0.5, zorder=6)
    ax.axhline(0, color="k", lw=0.8, zorder=0)
    return out


def fig_fan(runs, BW, tab):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    report = {}
    for ax, k in zip(axs, ("raibert", "vpp_mpc")):
        c = runs[k]
        ss = np.flatnonzero(c["t"] < c["tpush"])
        st = stances(c["con"][ss, 0], lo=0.5)
        a, b = st[1]
        cps = draw_pair(ax, c, 0, a, b, BW)
        dz = tab[k]["hind"]["cp_dz"]
        if cps[3][1] < -0.02:
            ax.annotate(f"hind lines meet\n{abs(dz):.1f} $l_0$ below the hip", xy=(-0.2, 0.0),
                        xytext=(-0.12, 0.43), fontsize=7, ha="left")
        report[k] = cps
        ax.set_title(NAMES[k])
        ax.set_aspect("equal")
        ax.set_xlim(-0.42, 0.42)
        ax.set_ylim(-0.03, 0.55)
        ax.set_xlabel("forward of the trunk [m]")
    axs[0].set_ylabel("height [m]")
    h = [plt.Line2D([], [], color=FORE, lw=1, label="fore leg GRF"),
         plt.Line2D([], [], color=HIND, lw=1, label="hind leg GRF"),
         plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec="k", label="VPP"),
         plt.Line2D([], [], ls="", marker="o", ms=4, color="0.5", mec="k", mew=0.5, label="lines' closest point")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "vpp_fan")
    return report


# --------------------------------------------------------------------------
# tables: GRF-VPP angle and joint torque/work, fore and hind separately
# --------------------------------------------------------------------------
def limb_tables(runs):
    out = {}
    for k in KEYS:
        c = runs[k]
        ss = np.flatnonzero(c["t"] < c["tpush"])
        n_str = len(ss) * DT / T
        row = {}
        for limb, legs in (("fore", FORE_LEGS), ("hind", HIND_LEGS)):
            ang, w, Pp, Ff = [], [], [], []
            for i in legs:
                for n in ss:
                    f = c["F"][n, i]
                    if f[2] <= 5.0:
                        continue
                    fs, ls = sag_f(c, f, n), sag(c, c["vpp"][n, i], n) - sag(c, c["P"][n, i], n)
                    ang.append(abs(np.degrees(np.arctan2(fs[0], fs[1]) - np.arctan2(ls[0], ls[1]))))
                    w.append(f[2])
                    p = sag(c, c["P"][n, i], n) - sag(c, c["thigh"][n, i], n)
                    Pp.append(p); Ff.append(fs)
            cp = fit_point(np.array(Pp), np.array(Ff), np.linalg.norm(Ff, axis=1)) / L0
            stn = c["F"][ss][:, legs, 2] > 5.0
            tau, qd = c["tau"][ss][:, legs], c["qd"][ss][:, legs]
            p = tau * qd
            row[limb] = {
                "angle": float(np.average(ang, weights=w)),
                "cp_dx": float(cp[0]), "cp_dz": float(cp[1]),
                "tau": [float(np.abs(tau[..., j][stn]).mean()) for j in range(3)],
                "W_pos": float(np.clip(p, 0, None).sum() * DT / len(legs) / n_str),
                "W_neg": float(np.clip(p, None, 0).sum() * DT / len(legs) / n_str),
                "imp_x": float(sum((c["F"][ss][:, i] * c["hx"][ss]).sum(1).clip(None, 0).sum() for i in legs)
                               * DT / len(legs) / n_str),
                "imp_x_pos": float(sum((c["F"][ss][:, i] * c["hx"][ss]).sum(1).clip(0, None).sum() for i in legs)
                                   * DT / len(legs) / n_str),
            }
        out[k] = row
    return out


# --------------------------------------------------------------------------
# reference tracking: CoM over one stride, averaged over the steady strides
# --------------------------------------------------------------------------
def fig_tracking(runs):
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.6), sharex=True)
    nb = int(round(T / DT))
    s = np.arange(nb) / nb
    for k in KEYS:
        c = runs[k]
        ss = np.flatnonzero(c["t"] < c["tpush"])
        n_str = len(ss) // nb
        X = c["x"][ss[:n_str * nb]].reshape(n_str, nb, -1)
        hx, hy = c["hx"][ss[:n_str * nb]].reshape(n_str, nb, 3), c["hy"][ss[:n_str * nb]].reshape(n_str, nb, 3)
        d = X[:, :, 0:3] - X[:, :1, 0:3]                    # displacement from the start of the stride
        v = X[:, :, 6:9]
        curves = [np.sum(d * hx, 2), np.sum(d * hy, 2), X[:, :, 2],
                  np.sum(v * hx, 2), np.sum(v * hy, 2), v[:, :, 2]]
        for ax, y in zip(axs.ravel(), curves):
            ax.plot(s, y.mean(0), color=LINE[k], lw=1, label=NAMES[k])
    refs = [VX_D * T * s, 0 * s, Z_D + 0 * s, VX_D + 0 * s, 0 * s, 0 * s]
    labels = ["$x$ [m]", "$y$ [m]", "$z$ [m]", "$\\dot x$ [m/s]", "$\\dot y$ [m/s]", "$\\dot z$ [m/s]"]
    for ax, r, lab in zip(axs.ravel(), refs, labels):
        ax.plot(s, r, "k--", lw=0.8, label="reference")
        ax.set_ylabel(lab)
        ax.grid(lw=0.3)
    for ax in axs[1]:
        ax.set_xlabel("stride phase")
    axs[0, 0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "tracking")


# --------------------------------------------------------------------------
# forward push: GRF and VPP over the stances after the push, and the velocity
# --------------------------------------------------------------------------
def fig_push(runs, BW, D):
    F_push, T_push = D["push"]
    n_col = 5
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(5, n_col, height_ratios=[1, 1, 0.62, 0.62, 0.62], hspace=0.3, wspace=0.05)
    shown = {}
    for r, k in enumerate(("raibert", "vpp_mpc")):
        c = runs[k]
        tp = c["tpush"]
        # stance phases of the gait schedule (the robot may lose contact for a moment after the push)
        st = sorted([(a, b, i) for i in (0, 1) for a, b in stances(c["con"][:, i], lo=0.5)])
        j0 = max(j for j, (a, b, _) in enumerate(st) if c["t"][a] <= tp)      # stance in which the push starts
        sel = st[j0 - 1:j0 - 1 + n_col]
        shown[k] = sel
        titles = ["before"] + ["push"] + [f"+{j}" for j in range(1, n_col - 1)]
        for j, (a, b, fore) in enumerate(sel):
            ax = fig.add_subplot(gs[r, j])
            draw_pair(ax, c, fore, a, b, BW, n_arrows=10, scale=0.3, ext=0.5, fit=False)
            ax.set_xlim(-0.36, 0.36); ax.set_ylim(-0.03, 0.5); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"stance {titles[j]}", fontsize=7.5)
            if j == 0:
                ax.text(-0.36, 0.48, NAMES[k], fontsize=8, va="top")
            ang, w = [], []                                 # f_z-weighted GRF-VPP angle of the pair
            for i in (fore, DIAG[fore]):
                for n in range(a, b):
                    f = c["F"][n, i]
                    if f[2] > 5:
                        fs, ls = sag_f(c, f, n), sag(c, c["vpp"][n, i], n) - sag(c, c["P"][n, i], n)
                        ang.append(np.degrees(np.arctan2(fs[0], fs[1]) - np.arctan2(ls[0], ls[1])))
                        w.append(f[2])
            ax.text(0.0, -0.075, f"{np.average(np.abs(ang), weights=w):.1f}°", ha="center", fontsize=7)
    panels = (("$\\dot x$ [m/s]", lambda c: np.sum(c["x"][:, 6:9] * c["hx"], 1), VX_D, (0.3, 1.2)),
              ("$z$ [m]", lambda c: c["x"][:, 2], None, None),
              ("$\\dot z$ [m/s]", lambda c: c["x"][:, 8], 0.0, None))
    for p, (lab, fn, ref, yl) in enumerate(panels):
        ax = fig.add_subplot(gs[2 + p, :])
        c = c0 = runs["raibert"]
        for j, (a, b, _) in enumerate(shown["raibert"]):        # stance windows of the Raibert row
            ax.axvspan(c["t"][a] - c["tpush"], c["t"][b - 1] - c["tpush"], color="0.9" if j % 2 else "0.96", lw=0)
        ax.axvspan(0, T_push, color="0.6", alpha=0.5, lw=0)
        for k in ("raibert", "vpp_mpc"):
            c = runs[k]
            ax.plot(c["t"] - c["tpush"], fn(c), color=LINE[k], lw=0.9, label=NAMES[k])
        if ref is not None:
            ax.axhline(ref, color="k", ls="--", lw=0.8, label="reference" if p == 0 else None)
        ax.set_xlim(-0.6, 2.5)
        if yl:
            ax.set_ylim(*yl)
        ax.set_ylabel(lab, fontsize=8)
        ax.tick_params(labelsize=6.5)
        if p == 2:
            ax.set_xlabel("time after push onset [s]", fontsize=8)
        else:
            ax.tick_params(labelbottom=False)
        if p == 0:
            for j, (a, b, _) in enumerate(shown["raibert"]):
                ax.text((c0["t"][a] + c0["t"][b - 1]) / 2 - c0["tpush"], yl[1] + 0.02,
                        ["before", "push", "+1", "+2", "+3"][j], ha="center", fontsize=6.5)
        ax.grid(lw=0.3)
        if p == 0:
            ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=4)
    save(fig, "push")


def push_numbers(runs, D):
    out = {}
    for k in KEYS:
        c = runs[k]
        t = c["t"] - c["tpush"]
        vx = np.sum(c["x"][:, 6:9] * c["hx"], 1)
        v0 = vx[t < 0].mean()
        band = 0.05
        off = np.flatnonzero((t > 0) & (np.abs(vx - v0) > band))
        out[k] = {"v_steady": float(v0), "v_peak": float(vx[t > 0].max()),
                  "t_settle": float(t[off[-1]]) if len(off) else 0.0,
                  "stride_mean": [float(vx[(t >= i * T) & (t < (i + 1) * T)].mean()) for i in range(5)]}
    return out


# --------------------------------------------------------------------------
# force alignment over the stance, fore and hind (same data and definition as Table alignment)
# --------------------------------------------------------------------------
def fig_alignment(runs, tab):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    bins = np.linspace(0, 1, 11)
    mid = 0.5 * (bins[1:] + bins[:-1]) * 100
    for ax, (limb, legs) in zip(axs, (("fore", FORE_LEGS), ("hind", HIND_LEGS))):
        for k in KEYS:
            c = runs[k]
            ss = np.flatnonzero(c["t"] < c["tpush"])
            prog, ang, w = [], [], []
            for i in legs:
                for a, b in stances(c["con"][ss, i], lo=0.5):
                    for n in ss[a:b]:
                        f = c["F"][n, i]
                        if f[2] <= 5.0:
                            continue
                        fs, ls = sag_f(c, f, n), sag(c, c["vpp"][n, i], n) - sag(c, c["P"][n, i], n)
                        prog.append((n - ss[a]) / (b - a))
                        ang.append(abs(np.degrees(np.arctan2(fs[0], fs[1]) - np.arctan2(ls[0], ls[1]))))
                        w.append(f[2])
            prog, ang, w = map(np.array, (prog, ang, w))
            idx = np.clip(np.digitize(prog, bins) - 1, 0, len(mid) - 1)
            m = [np.average(ang[idx == j], weights=w[idx == j]) if np.any(idx == j) else np.nan for j in range(len(mid))]
            ax.plot(mid, m, color=LINE[k], lw=1, marker="o", ms=3,
                    label=f"{NAMES[k]} (mean {tab[k][limb]['angle']:.1f}°)")
        ax.set_title(f"{limb} legs")
        ax.set_xlabel("stance progress [%]")
        ax.grid(lw=0.3)
        ax.legend(frameon=False)
    axs[0].set_ylabel("GRF-VPP angle [deg]")
    fig.tight_layout()
    save(fig, "vpp_alignment")


# --------------------------------------------------------------------------
# reference tracking from the start: CoM position and velocity
# --------------------------------------------------------------------------
def fig_tracking_start():
    D = np.load(RES / "paper_startup.npz")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.4), sharex=True)
    for k in KEYS:
        A = D[k]
        t = A[:, 0]
        ys = [A[:, 2] - A[0, 2], A[:, 3] - A[0, 3], A[:, 4], A[:, 8], A[:, 9], A[:, 10]]
        for ax, y in zip(axs.ravel(), ys):
            ax.plot(t, y, color=LINE[k], lw=0.8, label=NAMES[k])
    A = D["raibert"]; t = A[:, 0]
    vx_r = A[:, 14]
    x_r = np.concatenate([[0], np.cumsum(0.5 * (vx_r[1:] + vx_r[:-1]) * np.diff(t))])
    refs = [x_r, 0 * t, np.where(t >= float(D["t_stand"]), Z_D, np.nan), vx_r, A[:, 15], 0 * t]
    labels = ["$x$ [m]", "$y$ [m]", "$z$ [m]", "$\\dot x$ [m/s]", "$\\dot y$ [m/s]", "$\\dot z$ [m/s]"]
    for ax, r, lab in zip(axs.ravel(), refs, labels):
        ax.plot(t, r, "k--", lw=0.8, label="reference")
        ax.set_ylabel(lab)
        ax.grid(lw=0.3)
    for ax in axs[1]:
        ax.set_xlabel("time [s]")
    axs[0, 0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "tracking")
    # numbers for the text: steady-state means and errors over the last 4 strides
    out = {}
    for k in KEYS:
        A = D[k]; s = A[:, 0] >= A[-1, 0] - 4 * T
        out[k] = {"vx": float(A[s, 8].mean()), "vx_err": float(A[s, 8].mean() - 0.5), "vy": float(A[s, 9].mean()),
                  "z": float(A[s, 4].mean()), "z_err": float(A[s, 4].mean() - Z_D),
                  "y_ptp_stride": float(np.ptp(A[s, 3]) if True else 0),
                  "vx_rms_err": float(np.sqrt(np.mean((A[s, 8] - 0.5) ** 2))),
                  "z_rms_err": float(np.sqrt(np.mean((A[s, 4] - Z_D) ** 2))),
                  "x_err_end": float((A[-1, 2] - A[0, 2]) - x_r[-1])}
    return out


def export_csv(tab):
    """All raw data as CSV in results/study/paper_csv/."""
    out = RES / "paper_csv"
    out.mkdir(exist_ok=True)
    D = np.load(RES / "paper_runs.npz")
    head = []
    for name, n in SPEC:
        if n == 1:
            head.append(name)
        elif name == "x":
            head += ["com_x", "com_y", "com_z", "roll", "pitch", "yaw", "vx", "vy", "vz", "wx", "wy", "wz", "g"]
        elif n == 3:
            head += [f"{name}_{a}" for a in "xyz"]
        elif n == 4:
            head += [f"{name}_{l}" for l in ("FL", "FR", "RL", "RR")]
        else:
            head += [f"{name}_{l}_{a}" for l in ("FL", "FR", "RL", "RR") for a in ("xyz" if name not in ("tau", "qd") else ("hip", "thigh", "knee"))]
    for k in KEYS:
        np.savetxt(out / f"run_{k}.csv", D[k], delimiter=",", header=",".join(head), comments="", fmt="%.6g")
    S_ = np.load(RES / "paper_startup.npz")
    h2 = "t,phase,com_x,com_y,com_z,roll,pitch,yaw,vx,vy,vz,wx,wy,wz,cmd_vx,cmd_vy,cmd_wz"
    for k in KEYS:
        np.savetxt(out / f"startup_{k}.csv", S_[k], delimiter=",", header=h2, comments="", fmt="%.6g")
    (out / "README.txt").write_text(
        "run_<ctrl>.csv: Paper_runs.py, 2 ms samples, 4 steady strides, push (push>0), 8 strides. World frame, SI units.\n"
        "  F/P: measured contact force on the foot and contact point; Fp: MPC force; con: scheduled contact;\n"
        "  tau/qd: joint torque and velocity; thigh/knee/foot: positions; vpp: VPP positions; x: CoM state (MPC).\n"
        f"  push onset times [s]: { {k: float(D[k + '_tpush']) for k in KEYS} }\n"
        "startup_<ctrl>.csv: from t=0 (stand 0.5 s, command ramp 1 s), 2 ms samples.\n"
        "tables.json: all numbers in the tables (also Floquet: matrix A, eigenvectors).\n")
    (out / "tables.json").write_text(json.dumps(tab, indent=1))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    runs, D = load_runs()
    BW = 15.206 * 9.81
    tab = {"limb": limb_tables(runs), "push": push_numbers(runs, D)}
    fig_fan(runs, BW, tab["limb"])
    fig_alignment(runs, tab["limb"])
    tab["tracking"] = fig_tracking_start()
    fig_push(runs, BW, D)
    fl = RES / "paper_floquet.json"
    if fl.exists():
        tab["floquet"] = json.loads(fl.read_text())
    (RES / "paper_tables.json").write_text(json.dumps(tab, indent=1))
    export_csv(tab)
    print("tracking", json.dumps(tab["tracking"], indent=0))
    for k in KEYS:
        for limb in ("fore", "hind"):
            r = tab["limb"][k][limb]
            print(f"{k:8s} {limb}: angle {r['angle']:.1f} deg, lines meet dx {r['cp_dx']:+.2f} dz {r['cp_dz']:+.2f} l0,"
                  f" |tau| {np.round(r['tau'], 2)}, W+ {r['W_pos']:.2f} W- {r['W_neg']:.2f} J/stride,"
                  f" brake {r['imp_x']:.2f} prop {r['imp_x_pos']:.2f} Ns")
        print("   push", {a: np.round(b, 3) for a, b in tab["push"][k].items()})
        if "floquet" in tab:
            f = tab["floquet"][k]
            print("   floquet", round(f["rho"], 3), round(f["rho_lo"], 3), round(f["rho_hi"], 3),
                  np.round(f["multipliers_abs"][:4], 3), "R2", round(f["fit_r2"], 3))
