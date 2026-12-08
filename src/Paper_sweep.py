"""
VPP position sweep for the paper: GRF horizontal impulse and force alignment of
the fore and hind limbs as a function of the VPP position of that limb.

One limb's VPP is moved over a (d, h) grid (in l0 = 0.25 m, d > 0 toward the
body center: fore behind the shoulder, hind ahead of the hip), the other limb
stays at the paper setting (d = 0, h = 0.4). Controller: VPP + MPC (w = 1e-4)
or VPP planner only (w = 0). After 10 strides of walking, 4 strides are logged.

    python Paper_sweep.py            # all runs, parallel -> results/study/paper_sweep.json
    python Paper_sweep.py stab       # + Floquet multipliers -> results/study/paper_sweep_stab.json
"""
import json
import os
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

import numpy as np

import Stability as S
import Study as St
from Paper_forces import contact_forces
from Utils import rot_z

L0 = 0.25
D_GRID = [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
H_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
BASE = {"d_fore": 0.0, "h_fore": 0.4, "d_hind": 0.0, "h_hind": 0.4}
CTRL = {"vpp_mpc": (1e-4, True), "vpp": (0.0, True)}
LOG_STRIDES = 4
STAB = "stab" in sys.argv[1:]     # also Floquet multipliers (N_PAIRS push pairs), much slower
N_PAIRS = 20


def spec(ctrl, limb, d, h):
    w, foot = CTRL[ctrl]
    vpp = dict(BASE, **{f"d_{limb}": d, f"h_{limb}": h})
    return {"name": f"{ctrl}_{limb}_d{d:g}_h{h:g}", "policy": "pivot", "policy_kw": {"k": 0.17},
            "pivot": {"mode": "fixed", "per_leg": True, "foot_gain": 0.1, "weight": w, "use_foot": foot, **vpp}}


def run(args):
    ctrl_key, limb, d, h = args
    sp = spec(ctrl_key, limb, d, h)
    out = {"ctrl": ctrl_key, "limb": limb, "d": d, "h": h, "ok": False}
    try:
        exp, ctrl, pm = St.build(sp)
        cmd = exp.command()
        if not S.to_section(ctrl, 10, cmd):
            return out
        m, d_ = ctrl.model, ctrl.data
        feet, floor = list(ctrl.st.foot_geoms_idx), m.geom("floor").id
        V = pm.leg_pivots_b
        acc = {l: {"Jp": 0.0, "Jn": 0.0, "Jz": 0.0, "ang": [], "w": []} for l in ("fore", "hind")}
        vx = []

        def cb(m_, dd, c):
            F, P = contact_forces(m_, dd, feet, floor)
            x = c.st.mpc_state_centroidal(c.params["I_body"], c.params["com_b"])
            R = rot_z(x[5])
            hx = R[:, 0]
            vpp = dd.qpos[:3] + V @ R.T
            vx.append(x[6:9] @ hx)
            for i in range(4):
                a = acc["fore" if i < 2 else "hind"]
                f = F[i]
                if f[2] <= 5.0:
                    continue
                fx = f @ hx
                a["Jp"] += max(fx, 0.0) * c.sim_dt
                a["Jn"] += min(fx, 0.0) * c.sim_dt
                a["Jz"] += f[2] * c.sim_dt
                l = vpp[i] - P[i]
                a["ang"].append(np.degrees(np.arctan2(fx, f[2]) - np.arctan2(l @ hx, l[2])))
                a["w"].append(f[2])

        ok = S.advance(ctrl, LOG_STRIDES * S.stride_steps(ctrl), cmd, callbacks=[cb])
        out["ok"] = bool(ok)
        n = 2 * LOG_STRIDES                                   # two legs per limb
        for l, a in acc.items():
            ang, w = np.array(a["ang"]), np.array(a["w"])
            out[l] = {"Jp": a["Jp"] / n, "Jn": a["Jn"] / n, "Jnet": (a["Jp"] + a["Jn"]) / n, "Jz": a["Jz"] / n,
                      "angle": float(np.average(np.abs(ang), weights=w)),
                      "angle_signed": float(np.average(ang, weights=w))}
        out["vx"] = float(np.mean(vx))
        v_d = cmd(d_.time)[0]
        out["vx_err"] = float(np.mean(vx) - v_d)
        out["vx_rms"] = float(np.sqrt(np.mean((np.array(vx) - v_d) ** 2)))
        if STAB and ok:
            fl = S.floquet(ctrl, cmd, n_pairs=N_PAIRS, strides=4, amp=0.5)
            out["floquet"] = {k: fl.get(k) for k in ("ok", "rho", "rho_lo", "rho_hi", "fit_r2", "cycle_residual")}
    except Exception as e:                                    # a fall or a solver failure
        out["err"] = repr(e)
    return out


if __name__ == "__main__":
    jobs = [(c, l, d, h) for c in CTRL for l in ("fore", "hind") for d in D_GRID for h in H_GRID]
    test = "test" in sys.argv[1:]
    if test:
        jobs = [("vpp_mpc", "fore", 0.0, 0.4)]
    with Pool(max(os.cpu_count() - 1, 1)) as pool:
        res = []
        for r in pool.imap_unordered(run, jobs):
            res.append(r)
            print(len(res), "/", len(jobs), r["ctrl"], r["limb"], r["d"], r["h"], r["ok"], flush=True)
    path = St.OUT / (("paper_sweep_stab" if STAB else "paper_sweep") + ("_test" if test else "") + ".json")
    path.write_text(json.dumps(res, indent=1))
