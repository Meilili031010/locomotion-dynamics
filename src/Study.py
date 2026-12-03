"""
Comparison study of foot placement / force methods on the Go2 trot.

    python Study.py raibert         Raibert gain grid + LIPM gain
    python Study.py pivot           fixed pivot grid
    python Study.py mle             online MLE pivot (Gaussian / oscillating)
    python Study.py em              EM integrated with the MPC
    python Study.py finalists       ROA + velocity sweep of the selected controllers

Every controller gets the same measurements (Stability.py). Results are
appended to results/study/<task>.jsonl, so an interrupted run can continue.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import itertools
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import Stability as S
from Cli import Experiment
from Foot_placement import POLICIES
from Pivot import PivotCfg, PivotPlacement, attach

POLICIES["pivot"] = lambda **kw: PivotPlacement(**kw)
OUT = Path(__file__).resolve().parents[1] / "results" / "study"
V_NOMINAL = (0.5, 0.0, 0.0)
V_SWEEP = [(0.25, 0.0, 0.0), (0.5, 0.0, 0.0), (0.8, 0.0, 0.0), (1.0, 0.0, 0.0),
           (0.5, 0.15, 0.0), (0.4, 0.0, 0.5)]
LEARN_CYCLES = 44           # learning time of the adaptive pivots [strides]


def build(spec: dict, v_cmd=V_NOMINAL):
    exp = Experiment(policy=spec["policy"], policy_kw=dict(spec["policy_kw"]), v_cmd=tuple(v_cmd))
    model, data, ctrl = exp.build()
    pm = attach(ctrl, PivotCfg(**spec["pivot"])) if spec.get("pivot") else None
    return exp, ctrl, pm


def prepare(spec, v_cmd=V_NOMINAL):
    """Build, walk to steady state (adaptive pivots learn, then freeze)."""
    exp, ctrl, pm = build(spec, v_cmd)
    cmd = exp.command()
    adaptive = pm is not None and pm.learning
    if not S.to_section(ctrl, LEARN_CYCLES if adaptive else 10, cmd):
        return exp, ctrl, pm, cmd, False
    info = {}
    if adaptive:
        h = pm.history
        info = {"n_updates": len(h), "theta": pm.theta.tolist(), "Sigma_std": np.sqrt(np.diag(pm.Sigma)).tolist()}
        if len(h) > 8:
            info["theta_drift"] = float(np.abs(h[-1][1] - h[-5][1]).max())
        pm.freeze()
        if not S.advance(ctrl, 8 * S.stride_steps(ctrl), cmd):
            return exp, ctrl, pm, cmd, False
    ctrl.study_info = info
    return exp, ctrl, pm, cmd, True


def evaluate(spec: dict) -> dict:
    t0 = time.time()
    out = {"name": spec["name"], "spec": spec}
    try:
        exp, ctrl, pm, cmd, ok = prepare(spec)
        if not ok:
            return {**out, "ok": False, "reason": "fell in steady walk", "wall": time.time() - t0}
        out.update(getattr(ctrl, "study_info", {}))
        tr = S.tracking(ctrl, exp.v_cmd, cmd, strides=8)
        if not tr.get("ok"):
            return {**out, "ok": False, "reason": "fell in tracking", "wall": time.time() - t0}
        fl = S.floquet(ctrl, cmd, n_pairs=20, amp=0.5)
        out.update({k: _plain(v) for k, v in tr.items()})
        out["floquet"] = fl
        out["rho"] = fl.get("rho")
        out["ok"] = bool(fl.get("ok"))
        if not out["ok"]:
            out["reason"] = "fell during Floquet perturbation"
    except Exception:
        out.update(ok=False, reason=traceback.format_exc()[-400:])
    out["wall"] = time.time() - t0
    return out


def finalist(spec: dict) -> dict:
    """Refined Floquet (3 amplitudes), velocity sweep, two ROA slices."""
    t0 = time.time()
    out = {"name": spec["name"], "spec": spec}
    try:
        exp, ctrl, pm, cmd, ok = prepare(spec)
        if not ok:
            return {**out, "ok": False, "reason": "fell in steady walk"}
        out.update(getattr(ctrl, "study_info", {}))
        out["nominal"] = {k: _plain(v) for k, v in S.tracking(ctrl, exp.v_cmd, cmd, strides=8).items()}
        out["floquet"] = S.floquet(ctrl, cmd, n_pairs=60, strides=4, amp=0.5)
        out["roa_v"] = S.roa_radial(ctrl, cmd, (0, 1), 1.5)          # push in vx, vy [m/s]
        out["roa_w"] = S.roa_radial(ctrl, cmd, (3, 4), 6.0)          # push in wx, wy [rad/s]
        sweep = []
        for v in V_SWEEP:
            e2, c2, p2, cmd2, ok2 = prepare(spec, v)
            r = {"v_cmd": v, "ok": bool(ok2)}
            if ok2:
                r.update({k: _plain(x) for k, x in S.tracking(c2, v, cmd2, strides=8).items()})
            sweep.append(r)
        out["sweep"] = sweep
        out["ok"] = True
    except Exception:
        out.update(ok=False, reason=traceback.format_exc()[-400:])
    out["wall"] = time.time() - t0
    return out


def roa_only(spec: dict) -> dict:
    """ROA with first-failure search. Slices: (vx, vy) and (wx, wy) pushes at mid-stance."""
    t0 = time.time()
    out = {"name": spec["name"], "spec": spec}
    try:
        exp, ctrl, pm, cmd, ok = prepare(spec)
        if not ok:
            return {**out, "ok": False, "reason": "fell in steady walk"}
        out["roa_v"] = S.roa_first_failure(ctrl, cmd, (0, 1), 0.25, 5.0)
        out["roa_w"] = S.roa_first_failure(ctrl, cmd, (3, 4), 1.0, 20.0)
        out["ok"] = True
    except Exception:
        out.update(ok=False, reason=traceback.format_exc()[-400:])
    out["wall"] = time.time() - t0
    return out


def _plain(v):
    return v.item() if isinstance(v, np.generic) else v


def run_all(task: str, specs: list, fn=evaluate, workers: int = 8):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{task}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["name"] for l in path.read_text().splitlines() if l.strip()}
    todo = [s for s in specs if s["name"] not in done]
    print(f"{task}: {len(specs)} configs, {len(todo)} to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex, open(path, "a") as f:
        futs = [ex.submit(fn, s) for s in todo]
        for n, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            f.write(json.dumps(r) + "\n"); f.flush()
            if n % max(1, len(todo) // 20) == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


def load(task: str) -> list:
    path = OUT / f"{task}.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


# --------------------------------------------------------------------------
# Experiment grids
# --------------------------------------------------------------------------
RAIBERT_K = [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.20, 0.25, 0.30, 0.35, 0.40]
PIVOT_CX = [-0.08, -0.04, 0.0, 0.04, 0.08]
PIVOT_KAPPA = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]   # 1 / height above feet [1/m]
PIVOT_W = [1e-4, 1e-3, 1e-2]


def raibert_specs():
    s = [{"name": f"raibert_k{k:g}", "policy": "raibert", "policy_kw": {"k": k}} for k in RAIBERT_K]
    s.append({"name": "lipm_sqrt(h/g)", "policy": "lipm", "policy_kw": {"k": None}})
    return s


def select(rows, err_limit=0.15):
    """
    Pre-declared selection, the same for every method (at 0.5 m/s):
      stable : lowest rho with speed error <= 15%
      energy : lowest CoT with rho < 0.7 and speed error <= 15%
    (Speed error barely changes across gains, so it cannot rank controllers.)
    """
    good = [r for r in rows if r.get("ok") and r.get("rho") is not None and r["rho"] < 1.0
            and r["floquet"]["cycle_residual"] < 0.2]       # settled on a period-1 cycle
    a = [r for r in good if abs(r["vx_err"]) / V_NOMINAL[0] <= err_limit]
    b = [r for r in a if r["rho"] < 0.7]
    return (min(a, key=lambda r: r["rho"]) if a else None,
            min(b, key=lambda r: r["CoT"]) if b else None)


def best_k() -> float:
    """Base Raibert gain of the pivot methods: fixed at the value used for the pivot grid."""
    return 0.17


def pivot_specs():
    k = best_k()
    out = []
    def add(tag, cx, ka, w, foot):
        pol = "pivot" if foot else "raibert"
        out.append({"name": f"pivot_{tag}_cx{cx:g}_ka{ka:g}_w{w:g}", "policy": pol, "policy_kw": {"k": k},
                    "pivot": {"mode": "fixed", "cx": cx, "kappa": ka, "weight": w, "use_foot": foot}})
    for cx, ka in itertools.product(PIVOT_CX, PIVOT_KAPPA):
        if ka != 0.0:
            add("foot", cx, ka, 0.0, True)
        for w in PIVOT_W:
            add("mpc", cx, ka, w, False)
            if ka != 0.0:
                add("both", cx, ka, w, True)
    # low-gain foothold feedback: foot_gain * H = 0.05 m (full gain destabilizes, see README)
    for cx, ka in itertools.product(PIVOT_CX, PIVOT_KAPPA):
        if ka == 0.0:
            continue
        for w, tag in [(0.0, "footL")] + [(w, "bothL") for w in PIVOT_W]:
            out.append({"name": f"pivot_{tag}_cx{cx:g}_ka{ka:g}_w{w:g}", "policy": "pivot", "policy_kw": {"k": k},
                        "pivot": {"mode": "fixed", "cx": cx, "kappa": ka, "weight": w, "use_foot": True,
                                  "foot_gain": 0.05 * abs(ka)}})
    return out


PERLEG_D = [-0.04, 0.0, 0.04, 0.08]      # pivot offset toward the body center [m]
PERLEG_H = [0.0, 0.1, 0.2, 0.35, 0.5]     # pivot height above the hip point [m]
PERLEG_W = [1e-4, 1e-3]


def perleg_specs():
    """Per-leg VPP grid (one pivot per limb). Foot gain fixed at 0.1."""
    out = []
    for d, hh in itertools.product(PERLEG_D, PERLEG_H):
        piv = {"mode": "fixed", "per_leg": True, "d_in": d, "h_hip": hh, "foot_gain": 0.1}
        out.append({"name": f"leg_foot_d{d:g}_h{hh:g}_w0", "policy": "pivot", "policy_kw": {"k": 0.17},
                    "pivot": {**piv, "weight": 0.0, "use_foot": True}})
        for w in PERLEG_W:
            out.append({"name": f"leg_mpc_d{d:g}_h{hh:g}_w{w:g}", "policy": "raibert", "policy_kw": {"k": 0.17},
                        "pivot": {**piv, "weight": w, "use_foot": False}})
            out.append({"name": f"leg_both_d{d:g}_h{hh:g}_w{w:g}", "policy": "pivot", "policy_kw": {"k": 0.17},
                        "pivot": {**piv, "weight": w, "use_foot": True}})
    return out


# Dog trot values (Andrada et al. 2023, Table 5), in leg lengths:
#   fore: 0.19-0.89 above, 0.15-0.23 behind the shoulder (means ~0.5, 0.2)
#   hind: 0.03-0.25 above, 0.01-0.18 ahead of the hip (means ~0.2, 0.07)
BIO = {"d_fore": 0.2, "h_fore": 0.5, "d_hind": 0.07, "h_hind": 0.2}
FORE_D = [0.0, 0.1, 0.2, 0.3]
FORE_H = [0.0, 0.25, 0.5, 0.75, 1.0]
HIND_D = [0.0, 0.05, 0.1, 0.2]
HIND_H = [-0.1, 0.0, 0.1, 0.2, 0.3]


def _limb_spec(tag, vpp, w, foot):
    name = (f"{tag}_f{vpp['d_fore']:g},{vpp['h_fore']:g}_h{vpp['d_hind']:g},{vpp['h_hind']:g}_w{w:g}")
    return {"name": name, "policy": "pivot" if foot else "raibert", "policy_kw": {"k": 0.17},
            "pivot": {"mode": "fixed", "per_leg": True, "foot_gain": 0.1, "weight": w,
                      "use_foot": foot, **vpp}}


def limb_specs(stage: str):
    """Fore/hind VPP search. stage 'fore' / 'hind': one limb varies, the other at BIO."""
    out = []
    if stage == "fore":
        grid = [{**BIO, "d_fore": d, "h_fore": h} for d, h in itertools.product(FORE_D, FORE_H)]
    else:
        grid = [{**BIO, "d_hind": d, "h_hind": h} for d, h in itertools.product(HIND_D, HIND_H)]
    for vpp in grid:
        out.append(_limb_spec("limb_foot", vpp, 0.0, True))
        out.append(_limb_spec("limb_both", vpp, 1e-4, True))
    return out


def limb_refine_specs():
    """Joint fore x hind refinement around the best of each one-limb grid (lowest CoT)."""
    out = []
    picks = {}
    for stage, kd, kh, D, H in (("limb_fore", "d_fore", "h_fore", FORE_D, FORE_H),
                                ("limb_hind", "d_hind", "h_hind", HIND_D, HIND_H)):
        good = [r for r in load(stage) if r["name"].startswith("limb_both") and r.get("ok") and r["rho"] < 1
                and r["floquet"]["cycle_residual"] < 0.2]
        b = min(good, key=lambda r: r["CoT"])["spec"]["pivot"]
        dd = sorted({b[kd]} | {D[max(D.index(b[kd]) - 1, 0)], D[min(D.index(b[kd]) + 1, len(D) - 1)]})
        hh = sorted({b[kh]} | {H[max(H.index(b[kh]) - 1, 0)], H[min(H.index(b[kh]) + 1, len(H) - 1)]})
        picks[stage] = (kd, dd, kh, hh)
    (k1, d1, k2, h1), (k3, d3, k4, h3) = picks["limb_fore"], picks["limb_hind"]
    for a, b_, c, e in itertools.product(d1, h1, d3, h3):
        vpp = {k1: a, k2: b_, k3: c, k4: e}
        for w in (1e-4, 1e-3):
            out.append(_limb_spec("limb_both", vpp, w, True))
    return out


def adaptive_specs(mode: str):
    """Online MLE (plug-in pivot) or EM (E-step inside the MPC), same grid for both."""
    out = []
    for ka, w, harm, sd, foot in itertools.product((0.5, 1.0, 2.0), (1e-4, 1e-3), (False, True),
                                                   (0.03, 0.10), (False, True)):
        tag = f"{mode}_{'osc' if harm else 'gauss'}_{'both' if foot else 'mpc'}_ka{ka:g}_w{w:g}_sd{sd:g}"
        out.append({"name": tag, "policy": "pivot" if foot else "raibert", "policy_kw": {"k": best_k()},
                    "pivot": {"mode": mode, "cx": 0.0, "kappa": ka, "weight": w, "use_foot": foot,
                              "harmonics": harm, "sigma_d": sd}})
        if foot:                                       # same run with the low-gain foothold
            out.append({"name": tag.replace("_both_", "_bothL_"), "policy": "pivot", "policy_kw": {"k": best_k()},
                        "pivot": {"mode": mode, "cx": 0.0, "kappa": ka, "weight": w, "use_foot": True,
                                  "harmonics": harm, "sigma_d": sd, "foot_gain": 0.05 * ka}})
    return out


def finalist_specs():
    """Controllers measured in full. The same selection rule for every method."""
    picks = {}
    def put(label, r):
        if r is not None:
            picks.setdefault(r["name"], {**r["spec"], "labels": []})["labels"].append(label)
    rai = load("raibert")
    for r in rai:
        if r["name"] in ("raibert_k0.03", "lipm_sqrt(h/g)"):
            put("Raibert default" if "k0.03" in r["name"] else "LIPM gain", r)
    a, b = select([r for r in rai if r["name"].startswith("raibert")])
    put("Raibert best rho", a); put("Raibert best CoT", b)
    for task, nice in (("pivot", "Fixed pivot"), ("mle", "MLE"), ("em", "EM")):
        rows = load(task)
        a, b = select(rows)
        put(f"{nice} best rho", a); put(f"{nice} best CoT", b)
        above = [r for r in rows if r["spec"]["pivot"]["kappa"] > 0]
        a, b = select(above)
        put(f"{nice} best rho (pivot above)", a); put(f"{nice} best CoT (pivot above)", b)
        if task != "pivot":
            a, b = select([r for r in rows if r["spec"]["pivot"]["harmonics"]])
            put(f"{nice} oscillating best rho", a); put(f"{nice} oscillating best CoT", b)
    return [{**v, "name": k} for k, v in picks.items()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["raibert", "pivot", "mle", "em", "finalists", "roa", "perleg", "perleg_final", "limb_fore", "limb_hind", "limb_refine"])
    a = ap.parse_args()
    if a.task == "raibert":
        run_all("raibert", raibert_specs())
    elif a.task == "pivot":
        run_all("pivot", pivot_specs())
    elif a.task in ("limb_fore", "limb_hind"):
        run_all(a.task, limb_specs(a.task.split("_")[1]))
    elif a.task == "limb_refine":
        run_all(a.task, limb_refine_specs())
    elif a.task == "perleg":
        run_all("perleg", perleg_specs())
    elif a.task == "perleg_final":
        rows = load("perleg")
        picks = {}
        for tag, label in (("leg_foot", "VPP"), ("leg_both", "VPP + MPC"), ("leg_mpc", "MPC only")):
            _, e = select([r for r in rows if r["name"].startswith(tag)])
            if e is not None:
                picks[e["name"]] = {**e["spec"], "labels": [label]}
        # representative biology-like pivot: 4 cm toward the body center, 0.2 m above the hip
        by_name = {r["name"]: r for r in rows}
        for n, label in (("leg_foot_d0.04_h0.2_w0", "VPP (bio)"), ("leg_both_d0.04_h0.2_w0.0001", "VPP + MPC (bio)")):
            picks.setdefault(n, {**by_name[n]["spec"], "labels": []})["labels"].append(label)
        specs = [{**v, "name": k} for k, v in picks.items()]
        run_all("perleg_final", specs, fn=finalist)
        run_all("perleg_roa", specs, fn=roa_only)
    elif a.task == "roa":
        run_all("roa", [{k: v for k, v in r["spec"].items()} for r in load("finalists")], fn=roa_only)
    elif a.task == "finalists":
        run_all("finalists", finalist_specs(), fn=finalist)
    else:
        run_all(a.task, adaptive_specs(a.task))
