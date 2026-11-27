"""
Pivot-point methods: the ground forces of the stance legs point to a virtual
pivot c that is attached to the body.

    residual of one force f at foot p:    e = (c - p) x f

Three levels (PivotCfg.mode):
    fixed   c is a constant point in the heading frame
    mle     c ~ N(mu(phi), Sigma); mu and Sigma are re-estimated from the applied
            forces each time a new stance starts. The MPC uses them directly.
    em      same model, but every MPC solve also does an E-step: the posterior
            of the pivot given the previously planned forces sets the force cost.

Pivot model, heading frame, origin at the MPC base point:
    c_k = Phi(phi_k) theta + eps_k,     eps_k ~ N(0, Sigma)
    [f_k]x (c_k - p_k) ~ N(0, s^2 I)    a force only says "c is on this line"
With harmonics=True, trot symmetry sets the basis:
    x, z : 1, cos(4 pi phi), sin(4 pi phi)   (repeat every step)
    y    : 1, cos(2 pi phi), sin(2 pi phi)   (changes sign between diagonal pairs)

How a pivot acts on the controller:
    foot placement  shift both feet of the next stance pair so that their
                    midpoint (center of pressure) lies on the line through c
                    along the planned net force
    MPC cost        w * E[ ||(c - p) x f||^2 ] / ||c - p||^2 = f^T W f  (convex)
"""
from dataclasses import dataclass

import numpy as np

from Def import G
from Foot_placement import FootPlacement, Raibert
from Gait import p_terrain
from Utils import rot_z


@dataclass
class PivotCfg:
    mode: str = "fixed"          # fixed | mle | em
    cx: float = 0.0              # pivot x in the base frame [m]
    cy: float = 0.0
    kappa: float = 1.0           # 1 / (pivot height above the feet) [1/m]; 0 = vertical forces
    weight: float = 0.0          # MPC force-direction weight (0 = no MPC cost)
    use_foot: bool = True        # shift the footholds using the pivot
    max_shift: float = 0.05      # limit of the foothold shift [m]
    foot_gain: float = 1.0       # gain of the planned-force term in the foothold shift
    harmonics: bool = False      # phase-locked oscillation in the mean
    sigma_d: float = 0.03        # line noise [m] at half body weight (sets s)
    window_strides: int = 8      # data window of the estimator
    prior_tau: float = 0.05      # prior std of theta around its initial value [m]
    sigma0: float = 0.03         # prior pivot std [m] (inverse-Wishart scale)
    nu: float = 40.0             # prior strength of Sigma, in samples
    em_iters: int = 3            # EM iterations per estimator update
    learn_after: float = 4.0     # start learning after this many gait cycles
    min_fz: float = 5.0          # ignore forces below this [N]


def skew_batch(v: np.ndarray) -> np.ndarray:
    """(..., 3) -> (..., 3, 3) cross-product matrices."""
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


class PivotModel:
    def __init__(self, cfg: PivotCfg, zd: float, period: float, mass: float, z_foot: float = 0.022):
        if cfg.mode not in ("fixed", "mle", "em"):
            raise ValueError(f"unknown pivot mode {cfg.mode}")
        if cfg.mode != "fixed" and cfg.kappa == 0.0:
            raise ValueError("mle/em need a finite pivot (kappa != 0)")
        self.cfg, self.zd, self.T, self.z_foot = cfg, zd, period, z_foot
        self.parallel = cfg.kappa == 0.0             # pivot at infinity = vertical force lines
        cz = 0.0 if self.parallel else 1.0 / cfg.kappa - (zd - z_foot)
        self.n_theta = 9 if cfg.harmonics else 3
        self.theta = np.zeros(self.n_theta)
        self.theta[:3] = [cfg.cx, cfg.cy, cz]
        self.theta0 = self.theta.copy()
        self.Sigma = (cfg.sigma0 ** 2) * np.eye(3) if cfg.mode != "fixed" else np.zeros((3, 3))
        self.s = cfg.sigma_d * mass * -G / 2.0       # [N m], line noise at half body weight
        self.learning = cfg.mode != "fixed"
        self.buffer = []                             # one entry per stance sample
        self.max_samples = int(cfg.window_strides * period / 0.025 * 2)
        self._last_half = None
        self.history = []                            # (phase, theta, Sigma) after each update

    # ---- pivot mean ----
    def design(self, phi) -> np.ndarray:
        """(n, 3, n_theta) with theta order [x0, y0, z0, xc, xs, yc, ys, zc, zs]."""
        phi = np.atleast_1d(phi)
        D = np.zeros((phi.size, 3, self.n_theta))
        D[:, 0, 0] = D[:, 1, 1] = D[:, 2, 2] = 1.0
        if self.cfg.harmonics:
            c1, s1 = np.cos(2 * np.pi * phi), np.sin(2 * np.pi * phi)
            c2, s2 = np.cos(4 * np.pi * phi), np.sin(4 * np.pi * phi)
            D[:, 0, 3], D[:, 0, 4] = c2, s2
            D[:, 1, 5], D[:, 1, 6] = c1, s1
            D[:, 2, 7], D[:, 2, 8] = c2, s2
        return D

    def mean(self, phi) -> np.ndarray:
        return self.design(phi) @ self.theta

    def posterior(self, mu, p, f):
        """E-step. Batched: (n, 3) prior means, foot points, forces -> (c_hat, V)."""
        A = skew_batch(f)
        AtA = np.swapaxes(A, -1, -2) @ A / self.s ** 2
        Si = np.linalg.inv(self.Sigma)
        V = np.linalg.inv(Si + AtA)
        rhs = (Si @ mu[..., None] + AtA @ p[..., None])
        return (V @ rhs)[..., 0], V

    # ---- estimator ----
    def fit(self):
        """MAP-EM on the data window: updates theta and Sigma."""
        cfg = self.cfg
        phi = np.array([b[0] for b in self.buffer])
        p = np.array([b[1] for b in self.buffer])
        f = np.array([b[2] for b in self.buffer])
        D = self.design(phi)
        d = 3
        Psi = cfg.nu * cfg.sigma0 ** 2 * np.eye(d)
        prior_prec = np.eye(self.n_theta) / cfg.prior_tau ** 2
        for _ in range(cfg.em_iters):
            c_hat, V = self.posterior(D @ self.theta, p, f)
            Si = np.linalg.inv(self.Sigma)
            DtSi = np.swapaxes(D, 1, 2) @ Si
            H = (DtSi @ D).sum(axis=0) + prior_prec
            g = (DtSi @ c_hat[..., None]).sum(axis=0)[:, 0] + prior_prec @ self.theta0
            self.theta = np.linalg.solve(H, g)
            r = c_hat - D @ self.theta
            S = (r[..., None] @ r[:, None, :]).sum(axis=0) + V.sum(axis=0)
            Sig = (Psi + S) / (len(phi) + cfg.nu + d + 1)
            w, U = np.linalg.eigh(0.5 * (Sig + Sig.T))
            self.Sigma = (U * np.clip(w, 0.005 ** 2, 0.15 ** 2)) @ U.T   # guards against variance collapse
        self.history.append((float(phi[-1]), self.theta.copy(), self.Sigma.copy()))

    def freeze(self):
        self.learning = False

    def observe(self, phase, x0, contacts, p_foot, forces):
        """One applied MPC force per stance leg; refit when a new stance starts."""
        if not self.learning or phase < self.cfg.learn_after:
            return
        Rz = rot_z(x0[5])
        for i in np.flatnonzero(contacts):
            if forces[i, 2] > self.cfg.min_fz:
                self.buffer.append((phase, (p_foot[i] - x0[:3]) @ Rz, forces[i] @ Rz))
        if len(self.buffer) > self.max_samples:
            del self.buffer[:len(self.buffer) - self.max_samples]
        half = int(np.floor(2 * phase + 1e-6))
        if self._last_half is not None and half != self._last_half and len(self.buffer) >= 40:
            self.fit()
        self._last_half = half

    # ---- MPC cost ----
    def mpc_cost(self, contacts, r_foot, X_ref, com_b, phase0, plan) -> np.ndarray | None:
        """(12h, 12h) block-diagonal force cost, or None if the weight is 0."""
        w = self.cfg.weight
        if w <= 0.0:
            return None
        h = contacts.shape[0]
        P = np.zeros((12 * h, 12 * h))
        k, leg = np.nonzero(contacts)
        yaw = X_ref[k + 1, 5]
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.zeros((k.size, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        p_rel = r_foot[k, leg] + (Rz @ com_b[..., None])[..., 0]     # foot - base point, world
        p_h = (np.swapaxes(Rz, 1, 2) @ p_rel[..., None])[..., 0]     # heading frame

        if self.parallel:
            m_h = np.tile([0.0, 0.0, 1.0], (k.size, 1))
            V = np.zeros((k.size, 3, 3))
        else:
            phi = phase0 + (k + 1) * (plan.dt if plan is not None else 0.025) / self.T
            mu = self.mean(phi)
            V = np.broadcast_to(self.Sigma, (k.size, 3, 3)).copy()
            c_hat = mu
            if self.cfg.mode == "em" and plan is not None:
                # E-step from the previous plan, shifted by one MPC step
                kp = np.minimum(k + 1, h - 1)
                f_w = plan.forces[kp, leg]
                has = f_w[:, 2] > self.cfg.min_fz
                if has.any():
                    f_h = (np.swapaxes(Rz[has], 1, 2) @ f_w[has][..., None])[..., 0]
                    c_hat = mu.copy()
                    c_hat[has], V[has] = self.posterior(mu[has], p_h[has], f_h)
            m_h = c_hat - p_h

        n2 = (m_h ** 2).sum(axis=1)
        Sm = skew_batch(m_h)
        W = np.swapaxes(Sm, 1, 2) @ Sm
        tr = np.trace(V, axis1=1, axis2=2)
        W = (W + tr[:, None, None] * np.eye(3) - V) / n2[:, None, None]
        W_w = w * (Rz @ W @ np.swapaxes(Rz, 1, 2))
        j = 12 * k + 3 * leg
        for b in range(k.size):
            P[j[b]:j[b] + 3, j[b]:j[b] + 3] = W_w[b]
        return P


class PivotPlacement(FootPlacement):
    """
    Raibert foothold + a common shift of the next stance pair:
        delta = average over the stance of [ c_xy - foot_gain * H * F_xy / F_z ]
    so the pair's center of pressure is on the line through the pivot along
    the planned net force F. Vertical forces (kappa = 0): no shift.

    foot_gain scales the force term. Planned force tilt swings by about +-0.05
    within a swing and depends on the foothold itself, so with H ~ 1 m and gain 1
    the foothold and the MPC chase each other (tested: the shift saturates).
    """
    uses_plan = True

    def __init__(self, k: float = 0.03, max_offset: float = 0.2):
        super().__init__(max_offset)
        self.base = Raibert(k=k, max_offset=max_offset)
        self.model: PivotModel | None = None
        self.name = f"pivot(k={k:g})"

    def _raw(self, cfg):
        p = np.array(self.base._raw(cfg), dtype=float)
        m, plan = self.model, cfg.plan
        if m is None or plan is None or m.parallel or not m.cfg.use_foot:
            return p
        rows = plan.next_stance_rows(cfg.leg)
        if rows.size == 0:
            return p
        F = plan.forces[rows].sum(axis=1)
        ok = F[:, 2] > m.cfg.min_fz
        if not ok.any():
            return p
        rows, F = rows[ok], F[ok]
        Rz = rot_z(plan.X_pred[rows[0], 5])
        F_h = F @ Rz
        phi = (plan.t_gait0 + (rows + 1) * plan.dt) / m.T
        c = m.mean(phi)
        z0 = p_terrain(p)[2]
        H = plan.X_pred[rows, 2] + c[:, 2] - z0
        w = F[:, 2] / F[:, 2].sum()
        delta = (w[:, None] * (c[:, :2] - m.cfg.foot_gain * H[:, None] * F_h[:, :2] / F_h[:, 2:3])).sum(axis=0)
        n = np.linalg.norm(delta)
        if n > m.cfg.max_shift:
            delta *= m.cfg.max_shift / n
        p[:2] += Rz[:2, :2] @ delta
        return p


def attach(ctrl, cfg: PivotCfg) -> PivotModel:
    """Create the pivot model and connect it to the controller and its foot placement."""
    c = ctrl.cfg
    model = PivotModel(cfg, c.mpc_cfg.zd, c.gait_cfg.period, ctrl.params["mass"])
    ctrl.pivot = model
    if isinstance(ctrl.foot_placement, PivotPlacement):
        ctrl.foot_placement.model = model
    return model
