"""
Runs for the paper figures and tables: Raibert, VPP (planner only), and VPP+MPC,
with the VPP of the best search setting (one VPP per leg, 0.4 l0 above its joint).

One run per controller, at v_x^d = 0.5 m/s, after 10 strides of steady walking:
    4 strides of steady trot, then a forward push on the trunk (PUSH_F for
    PUSH_T, starting at mid-stance), then 8 strides of recovery.
Logged every 2 ms (see COLUMNS). Output: results/study/paper_runs.npz

    python Paper_runs.py            # runs
    python Paper_runs.py floquet    # Floquet multipliers of the three controllers, 60 push pairs
"""
import json
import os
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import Stability as S
import Study as St
from Paper_forces import contact_forces
from Utils import rot_z

VPP_H = 0.1                      # VPP height above the joint [m] = 0.4 l0, no horizontal offset
PIVOT = {"mode": "fixed", "per_leg": True, "d_in": 0.0, "h_hip": VPP_H, "foot_gain": 0.1}
SPECS = {
    "raibert": {"name": "raibert", "policy": "raibert", "policy_kw": {"k": 0.17}},
    "vpp": {"name": "vpp", "policy": "pivot", "policy_kw": {"k": 0.17},
            "pivot": {**PIVOT, "weight": 0.0, "use_foot": True}},
    "vpp_mpc": {"name": "vpp_mpc", "policy": "pivot", "policy_kw": {"k": 0.17},
                "pivot": {**PIVOT, "weight": 1e-4, "use_foot": True}},
}
STEADY, RECOVER = 4, 8           # strides logged before and after the push
PUSH_F, PUSH_T = 150.0, 0.1      # forward force on the trunk [N], duration [s]  (impulse 15 N s)
COLUMNS = ("t,phase,x(13: com pos, rpy, com vel, omega, g; world),base(3),F(4x3),P(4x3),Fplan(4x3),"
           "contacts(4),tau(4x3),qd(4x3),thigh(4x3),knee(4x3),foot(4x3),vpp(4x3),push(1)")
LEGS = ("FL", "FR", "RL", "RR")


def vpp_b(ctrl):
    """(4, 3) VPPs relative to the base origin, heading frame (same for all three controllers)."""
    return ctrl.hip_point_b + np.array([0.0, 0.0, VPP_H])


def run(key):
    exp, ctrl, pm = St.build(SPECS[key])
    if pm is not None:
        assert np.allclose(pm.leg_pivots_b, vpp_b(ctrl))
    cmd = exp.command()
    assert S.to_section(ctrl, 10, cmd)
    m, d = ctrl.model, ctrl.data
    feet, floor = list(ctrl.st.foot_geoms_idx), m.geom("floor").id
    thigh = [m.body(f"{l}_thigh").id for l in LEGS]
    calf = [m.body(f"{l}_calf").id for l in LEGS]
    base_id = ctrl.st.base_idx
    V = vpp_b(ctrl)
    rows = []

    def cb(m_, d_, c):
        if c.n_step % 2:
            return
        F, P = contact_forces(m_, d_, feet, floor)
        x = c.st.mpc_state_centroidal(c.params["I_body"], c.params["com_b"])
        base = d_.qpos[:3].copy()
        vpp = base + V @ rot_z(x[5]).T
        rows.append(np.concatenate([[d_.time, c.get_phase()], x, base, F.ravel(), P.ravel(),
                                    c.info_leg["forces"].ravel(), c.info_leg["contacts"].astype(float),
                                    c.st.jnt_tau.ravel(), c.st.jnt_vel.ravel(),
                                    d_.xpos[thigh].ravel(), d_.xpos[calf].ravel(), c.st.foot_pos.ravel(),
                                    vpp.ravel(), [d_.xfrc_applied[base_id, 0]]]))

    N = S.stride_steps(ctrl)
    ok = S.advance(ctrl, STEADY * N, cmd, callbacks=[cb])
    t_push = d.time
    yaw = ctrl.st.mpc_state_centroidal(ctrl.params["I_body"], ctrl.params["com_b"])[5]
    d.xfrc_applied[base_id, :3] = rot_z(yaw) @ np.array([PUSH_F, 0.0, 0.0])
    ok = ok and S.advance(ctrl, int(round(PUSH_T / ctrl.sim_dt)), cmd, callbacks=[cb])
    d.xfrc_applied[base_id, :] = 0.0
    ok = ok and S.advance(ctrl, RECOVER * N - int(round(PUSH_T / ctrl.sim_dt)), cmd, callbacks=[cb])
    print(key, "ok" if ok else "FELL", len(rows))
    return np.array(rows), t_push


def floquet():
    out = {}
    for key, spec in SPECS.items():
        exp, ctrl, pm, cmd, ok = St.prepare(spec)
        out[key] = S.floquet(ctrl, cmd, n_pairs=60, strides=4, amp=0.5)
        print(key, round(out[key]["rho"], 3), round(out[key]["rho_lo"], 3), round(out[key]["rho_hi"], 3))
    with open(St.OUT / "paper_floquet.json", "w") as f:
        json.dump(out, f, indent=1)


def startup(duration=5.0):
    """CoM state from the start (standing, command ramp, trot), every 2 ms, with the commanded velocity."""
    out = {}
    for key, spec in SPECS.items():
        exp, ctrl, pm = St.build(spec)
        cmd = exp.command()
        rows = []

        def cb(m_, d_, c):
            if c.n_step % 2:
                return
            x = c.st.mpc_state_centroidal(c.params["I_body"], c.params["com_b"])
            rows.append(np.concatenate([[d_.time, c.get_phase()], x[:12], cmd(d_.time)]))
        ok = S.advance(ctrl, int(round(duration / ctrl.sim_dt)), cmd, callbacks=[cb])
        print(key, "ok" if ok else "FELL", len(rows))
        out[key] = np.array(rows)
    np.savez(St.OUT / "paper_startup.npz", **out, t_stand=ctrl.cfg.t_stand,
             columns="t,phase,com pos(3),rpy(3),com vel(3),omega(3),cmd(vx,vy,wz) [world, body cmd]")


if __name__ == "__main__":
    if sys.argv[1:] == ["floquet"]:
        floquet()
    elif sys.argv[1:] == ["startup"]:
        startup()
    else:
        out = {}
        for key in SPECS:
            rows, t_push = run(key)
            out[key], out[key + "_tpush"] = rows, t_push
        np.savez(St.OUT / "paper_runs.npz", **out, columns=COLUMNS, push=[PUSH_F, PUSH_T], vpp_h=VPP_H)

