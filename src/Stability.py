"""
Shared stability and tracking measurements, the same for every controller.

Return map: stroboscopic section at gait phase = integer + 0.25 (mid-stance).
The controller is clock-driven, so this is a true return map. Phase 0 is not
used because contacts switch there.

Section coordinates (9), heading frame, so x, y, yaw drop out:
    z, roll, pitch, CoM velocity (3), centroidal angular velocity (3)
Legs are not included: they follow fast high-gain loops. A full-state finite
difference was tested and rejected: small joint/foot offsets hit contact and
friction switches, and the result changed erratically with the step size.

floquet()   least-squares return map from random antithetic base pushes,
            with a bootstrap confidence interval
tracking()  mean velocity error over whole strides, energy
roa()       radial bisection of velocity pushes applied at the section
"""
import numpy as np
import mujoco

from Metrics import EnergyMeter
from Sim import get_sim_state, is_fallen, push_velocity, set_sim_state
from Utils import rot_z

NAMES = ["z", "roll", "pitch", "vx", "vy", "vz", "wx", "wy", "wz"]
SECTION_PHASE = 0.25
# typical size of each coordinate: scales the fit; 1 unit = "acceptable" error in the ROA test
SCALE = np.array([0.015, 0.04, 0.04, 0.06, 0.06, 0.06, 0.25, 0.25, 0.25])
PUSH_SCALE = np.array([0.05, 0.05, 0.03, 0.15, 0.15, 0.15])    # random push std [m/s, rad/s]


def coords(ctrl) -> np.ndarray:
    """(9,) section coordinates of the current state."""
    mujoco.mj_forward(ctrl.model, ctrl.data)      # kinematics of the current state, no state change
    x = ctrl.st.mpc_state_centroidal(ctrl.params["I_body"], ctrl.params["com_b"])
    Rz = rot_z(x[5])
    return np.concatenate([[x[2], x[3], x[4]], Rz.T @ x[6:9], Rz.T @ x[9:12]])


def advance(ctrl, n: int, cmd, callbacks=()) -> bool:
    """n sim steps. Returns False if the robot fell."""
    m, d = ctrl.model, ctrl.data
    for _ in range(n):
        mujoco.mj_step1(m, d)
        ctrl.step(cmd(d.time))
        mujoco.mj_step2(m, d)
        for cb in callbacks:
            cb(m, d, ctrl)
        if is_fallen(d):
            return False
    return True


def stride_steps(ctrl) -> int:
    return int(round(ctrl.cfg.gait_cfg.period / ctrl.sim_dt))


def to_section(ctrl, cycles: float, cmd) -> bool:
    """Run until the start of gait cycle `cycles` (counted from the end of standing)."""
    target = int(round((ctrl.cfg.t_stand + (cycles + SECTION_PHASE) * ctrl.cfg.gait_cfg.period)
                       / ctrl.sim_dt))
    return advance(ctrl, max(target - ctrl.n_step, 0), cmd)


def snap(ctrl):
    return get_sim_state(ctrl.model, ctrl.data), ctrl.get_state(ctrl.init_mpc_info())


def restore(ctrl, sn):
    set_sim_state(ctrl.model, ctrl.data, sn[0])
    ctrl.set_state(sn[1])


def floquet(ctrl, cmd, settle_strides: int = 4, n_pairs: int = 24, strides: int = 4,
            amp: float = 1.0, seed: int = 0, n_boot: int = 300) -> dict:
    """
    Floquet multipliers of the 9-D return map, fitted from pushed trajectories.
    Each random push is applied with both signs. The half difference of the two
    responses cancels the even-order nonlinearity and any offset from the cycle:
        d_k = (s+_k - s-_k) / 2,     d_{k+1} ~ A d_k
    A is the least-squares fit over all trajectories and strides.
    rho_lo, rho_hi: 5-95% bootstrap interval, resampling whole trajectories.
    fit_r2: variance of d_{k+1} explained by the fit.
    """
    N = stride_steps(ctrl)
    if settle_strides and not advance(ctrl, settle_strides * N, cmd):
        return {"ok": False}
    base = snap(ctrl)
    s0 = coords(ctrl)
    if not advance(ctrl, N, cmd):
        return {"ok": False}
    residual = float(np.max(np.abs((coords(ctrl) - s0) / SCALE)))
    rng = np.random.default_rng(seed)
    trajs = []
    for _ in range(n_pairs):
        dv = amp * PUSH_SCALE * rng.standard_normal(6)
        runs = []
        for sign in (1.0, -1.0):
            restore(ctrl, base)
            push_velocity(ctrl.model, ctrl.data, sign * dv)
            y = [coords(ctrl)]
            for _ in range(strides):
                if not advance(ctrl, N, cmd):
                    restore(ctrl, base)
                    return {"ok": False, "fell_in_fit": True}
                y.append(coords(ctrl))
            runs.append(np.array(y))
        trajs.append((runs[0] - runs[1]) / 2.0 / SCALE)
    restore(ctrl, base)
    D = np.array(trajs)                                   # (pairs, strides + 1, 9)

    def fit(idx):
        X = D[idx, :-1].reshape(-1, 9)
        Y = D[idx, 1:].reshape(-1, 9)
        return np.linalg.lstsq(X, Y, rcond=1e-6)[0].T, X, Y

    A, X, Y = fit(np.arange(n_pairs))
    ev, V = np.linalg.eig(A)
    order = np.argsort(-np.abs(ev))
    ev, V = ev[order], V[:, order]
    boot = [np.abs(np.linalg.eigvals(fit(rng.integers(0, n_pairs, n_pairs))[0])).max()
            for _ in range(n_boot)]
    r2 = 1.0 - np.sum((Y - X @ A.T) ** 2) / max(np.sum(Y ** 2), 1e-12)
    return {"ok": True, "rho": float(np.abs(ev[0])), "rho_lo": float(np.percentile(boot, 5)),
            "rho_hi": float(np.percentile(boot, 95)), "multipliers_abs": np.abs(ev).tolist(),
            "multipliers_re": ev.real.tolist(), "multipliers_im": ev.imag.tolist(),
            "fit_r2": float(r2), "cycle_residual": residual,
            "A_scaled": A.tolist(), "coords": NAMES, "scale": SCALE.tolist(),
            "eigvec_scaled_abs": np.abs(V).T.tolist()}            # row i: |eigenvector| of multiplier i


def tracking(ctrl, v_cmd, cmd, strides: int = 8, settle_strides: int = 0) -> dict:
    """Velocity error and energy over whole strides. State must be on a section."""
    N = stride_steps(ctrl)
    if settle_strides and not advance(ctrl, settle_strides * N, cmd):
        return {"ok": False}
    meter = EnergyMeter(ctrl.model, ctrl, 0.0)
    vs = []

    def rec(m, d, c):
        meter(m, d, c)
        if c.n_step % 5 == 0:
            x = c.st.mpc_state_centroidal(c.params["I_body"], c.params["com_b"])
            vs.append((rot_z(x[5]).T @ x[6:9])[:2].tolist() + [x[11]])

    if not advance(ctrl, strides * N, cmd, callbacks=[rec]):
        return {"ok": False}
    v = np.asarray(vs)
    target = np.asarray(v_cmd, float)
    mean = v.mean(axis=0)
    e = meter.result()
    out = {"ok": True, "vx": float(mean[0]), "vy": float(mean[1]), "wz": float(mean[2]),
           "vx_err": float(mean[0] - target[0]), "vy_err": float(mean[1] - target[1]),
           "wz_err": float(mean[2] - target[2]),
           "v_rms": float(np.sqrt(np.mean(np.sum((v[:, :2] - target[:2]) ** 2, axis=1)))),
           "CoT": e.get("CoT_abs"), "CoT_pos": e.get("CoT_pos"), "power": e.get("power_abs"),
           "tau_hip": e.get("stance_|tau|_hip"), "tau_thigh": e.get("stance_|tau|_thigh"),
           "tau_calf": e.get("stance_|tau|_calf")}
    return out


def recovers(ctrl, base, s_ref, dv, cmd, max_strides: int = 30) -> bool:
    """Push from the section snapshot; True if the section state returns near the cycle."""
    restore(ctrl, base)
    push_velocity(ctrl.model, ctrl.data, dv)
    N = stride_steps(ctrl)
    inside = 0
    for _ in range(max_strides):
        if not advance(ctrl, N, cmd):
            return False
        err = np.abs(coords(ctrl) - s_ref) / SCALE
        inside = inside + 1 if err.max() < 1.0 else 0
        if inside >= 2:
            return True
    return False


def roa_radial(ctrl, cmd, axes: tuple, r_max: float, n_dirs: int = 12, bisect: int = 6) -> dict:
    """
    Largest recoverable push along each direction in a 2-D slice of the base
    velocity [vx, vy, vz, wx, wy, wz]. Assumes the region is star-shaped along
    each direction. Returns radii, enclosed area and equivalent radius.
    """
    base = snap(ctrl)
    s_ref = coords(ctrl)
    angles = 2 * np.pi * np.arange(n_dirs) / n_dirs
    radii = np.zeros(n_dirs)
    for j, a in enumerate(angles):
        u = np.zeros(6)
        u[axes[0]], u[axes[1]] = np.cos(a), np.sin(a)
        if recovers(ctrl, base, s_ref, r_max * u, cmd):
            radii[j] = r_max
            continue
        lo, hi = 0.0, r_max
        for _ in range(bisect):
            mid = 0.5 * (lo + hi)
            if recovers(ctrl, base, s_ref, mid * u, cmd):
                lo = mid
            else:
                hi = mid
        radii[j] = lo
    restore(ctrl, base)
    area = 0.5 * np.sum(radii ** 2) * (2 * np.pi / n_dirs)
    return {"angles": angles.tolist(), "radii": radii.tolist(), "area": float(area),
            "r_eq": float(np.sqrt(area / np.pi)), "r_min": float(radii.min())}


def roa_first_failure(ctrl, cmd, axes: tuple, step: float, r_max: float, n_dirs: int = 12) -> dict:
    """
    Push size along each direction of a 2-D slice is increased in fixed steps
    until the first failure. radius = last size that recovered, so the estimate
    is conservative and does not assume a star-shaped region. r_max is reported
    when nothing failed (check `censored`).
    """
    base = snap(ctrl)
    s_ref = coords(ctrl)
    angles = 2 * np.pi * np.arange(n_dirs) / n_dirs
    radii = np.zeros(n_dirs)
    sizes = np.arange(step, r_max + 1e-9, step)
    for j, a in enumerate(angles):
        u = np.zeros(6)
        u[axes[0]], u[axes[1]] = np.cos(a), np.sin(a)
        for r in sizes:
            if not recovers(ctrl, base, s_ref, r * u, cmd, max_strides=20):
                break
            radii[j] = r
    restore(ctrl, base)
    area = 0.5 * np.sum(radii ** 2) * (2 * np.pi / n_dirs)
    return {"angles": angles.tolist(), "radii": radii.tolist(), "area": float(area),
            "r_eq": float(np.sqrt(area / np.pi)), "r_min": float(radii.min()),
            "r_mean": float(radii.mean()), "censored": int(np.sum(radii >= sizes[-1] - 1e-9))}
