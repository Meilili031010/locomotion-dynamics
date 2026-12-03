"""
Record the actual ground reaction forces (MuJoCo contact forces, not the MPC
plan) for the GRF fan figure, as in Andrada et al. (2023), Fig. 2.

For Raibert and the best VPP controller of the search, after steady state,
every 2 ms over 4 strides: per foot the contact force on the robot and the
contact point, the base pose, and the knee position (to draw the legs).
Output: results/study/forces.npz
    python Paper_forces.py
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import mujoco
import numpy as np

import Stability as S
import Study as St

BEST = "leg_both_d0_h0.1_w0.0001"          # best of the search (refined Floquet, CoT within +10%)
RUNS = {
    "raibert": {"name": "raibert", "policy": "raibert", "policy_kw": {"k": 0.17}},
    "best": next(r for r in St.load("perleg") if r["name"] == BEST)["spec"],
}


def contact_forces(model, data, foot_ids, floor_id):
    """(4, 3) force on each foot from the floor (world), (4, 3) contact point."""
    F, P = np.zeros((4, 3)), np.full((4, 3), np.nan)
    f6 = np.zeros(6)
    for c in range(data.ncon):
        con = data.contact[c]
        g = (con.geom1, con.geom2)
        if floor_id not in g:
            continue
        other = g[1] if g[0] == floor_id else g[0]
        if other not in foot_ids:
            continue
        i = foot_ids.index(other)
        mujoco.mj_contactForce(model, data, c, f6)
        f = con.frame.reshape(3, 3).T @ f6[:3]          # force of geom1 on geom2, world
        F[i] += f if g[1] == other else -f
        P[i] = con.pos
    return F, P


def record(spec, strides=4):
    exp, ctrl, pm = St.build(spec)
    cmd = exp.command()
    S.to_section(ctrl, 10, cmd)
    m, d = ctrl.model, ctrl.data
    feet = list(ctrl.st.foot_geoms_idx)
    floor = m.geom("floor").id
    calf = [m.body(f"{leg}_calf").id for leg in ("FL", "FR", "RL", "RR")]
    thigh = [m.body(f"{leg}_thigh").id for leg in ("FL", "FR", "RL", "RR")]
    rows = []

    def cb(m_, d_, c):
        if c.n_step % 2:
            return
        F, P = contact_forces(m_, d_, feet, floor)
        rows.append(np.concatenate([[c.get_phase()], d_.qpos[:3], d_.xmat[1], F.ravel(), P.ravel(),
                                    d_.xpos[thigh].ravel(), d_.xpos[calf].ravel(), c.st.foot_pos.ravel(),
                                    c.info_leg["contacts"].astype(float)]))
    S.advance(ctrl, strides * S.stride_steps(ctrl), cmd, callbacks=[cb])
    piv = pm.leg_pivots_b.copy() if (pm is not None and pm.leg_pivots_b is not None) else np.full((4, 3), np.nan)
    return np.array(rows), piv, float(m.body_subtreemass[ctrl.st.base_idx])


if __name__ == "__main__":
    out = {}
    for k, spec in RUNS.items():
        rows, piv, mass = record(spec)
        out[k], out[k + "_pivots_b"] = rows, piv
        F = rows[:, 13:25].reshape(-1, 4, 3)
        print(k, "mean total fz / weight:", round(F[..., 2].sum(1).mean() / (mass * 9.81), 3))
    out["mass"] = mass
    np.savez(St.OUT / "forces.npz", **out,
             columns="phase,base(3),R_wb(9),F(4x3),P(4x3),thigh(4x3),knee(4x3),foot(4x3),contacts(4)")
