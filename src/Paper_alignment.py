"""
Short runs for the force-alignment figure (one per controller, 4 s each).
Logs, at every MPC solve after steady state: phase, base position and yaw,
stance feet and applied forces, and the per-leg pivots at the dog trot means (Andrada 2023) in
world coordinates. Output: results/study/alignment.npz
    python Paper_alignment.py
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import Stability as S
import Study as St
from Utils import rot_z

PIVOT = {"mode": "fixed", "per_leg": True, "use_foot": True, "foot_gain": 0.1,
         "d_fore": 0.2, "h_fore": 0.5, "d_hind": 0.07, "h_hind": 0.2}   # dog trot means, in leg lengths
RUNS = {
    # Raibert carries the same pivots with weight 0, only to measure the angle
    "raibert": {"name": "raibert", "policy": "raibert", "policy_kw": {"k": 0.17},
                "pivot": {**PIVOT, "weight": 0.0, "use_foot": False}},
    "vpp": {"name": "vpp", "policy": "pivot", "policy_kw": {"k": 0.17}, "pivot": {**PIVOT, "weight": 0.0}},
    "vpp_mpc": {"name": "vpp_mpc", "policy": "pivot", "policy_kw": {"k": 0.17}, "pivot": {**PIVOT, "weight": 1e-4}},
}


def record(spec):
    exp, ctrl, pm = St.build(spec)
    cmd = exp.command()
    S.to_section(ctrl, 10, cmd)
    rows = []

    def cb(m, d, c):
        if c.n_step % c.step_per_mpc:
            return
        x = c.st.mpc_state_centroidal(c.params["I_body"], c.params["com_b"])
        Rz = rot_z(x[5])
        piv = (x[:3] + pm.leg_pivots_b @ Rz.T).ravel()          # (4, 3) per-leg pivots, world
        rows.append(np.concatenate([[c.get_phase()], x[:3], [x[5]], piv,
                                    c.info_leg["contacts"].astype(float), c.st.foot_pos.ravel(),
                                    c.info_leg["forces"].ravel(), c.st.jnt_tau.ravel()]))
    S.advance(ctrl, 8 * S.stride_steps(ctrl), cmd, callbacks=[cb])
    return np.array(rows)


if __name__ == "__main__":
    out = {k: record(v) for k, v in RUNS.items()}
    np.savez(St.OUT / "alignment.npz", **out,
             columns="phase,base(3),yaw,pivots(4x3),contacts(4),feet(12),forces(12),tau(12)")
    print({k: v.shape for k, v in out.items()})
