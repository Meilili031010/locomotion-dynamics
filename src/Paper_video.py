"""
Simulator videos for the presentation: the measured GRFs (arrows from the
contact points), the line of each GRF extended upward, and the VPPs (spheres),
during steady trot and after a forward push (same push as Paper_runs.py).

Needs mujoco + opencv (e.g. the unitree_py310 env):
    python Paper_video.py
Output: paper/videos/
    <ctrl>_steady.mp4, <ctrl>_push.mp4          real time
    <ctrl>_steady_slow.mp4, <ctrl>_push_slow.mp4  1/4 speed
    compare_push_slow.mp4, compare_steady_slow.mp4  Raibert | VPP+MPC side by side
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

import cv2
import mujoco
import numpy as np

import Stability as S
import Study as St
from Paper_forces import contact_forces
from Paper_runs import PUSH_F, PUSH_T, SPECS, vpp_b
from Utils import rot_z

OUT = Path(__file__).resolve().parents[1] / "paper" / "videos"
W, H = 1280, 720
FRAME_DT = 0.01                   # one frame per 10 ms of sim time
STEADY_S, AFTER_S = 3.0, 2.5      # seconds shown before the push onset and after it
SCALE = 0.45                      # arrow length per body weight [m]
FORE = (0.85, 0.20, 0.15, 1.0)
HIND = (0.13, 0.40, 0.75, 1.0)
LABEL = {"raibert": "Raibert", "vpp": "VPP", "vpp_mpc": "VPP + MPC"}


def add_geom(scn, gtype, rgba, a=None, b=None, width=0.01, pos=None, size=None):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.zeros(3) if size is None else np.asarray(size, float),
                        np.zeros(3) if pos is None else np.asarray(pos, float), np.eye(3).ravel(),
                        np.asarray(rgba, np.float32))
    if a is not None:
        mujoco.mjv_connector(g, gtype, width, np.asarray(a, float), np.asarray(b, float))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1


def record(key):
    exp, ctrl, pm = St.build(SPECS[key])
    cmd = exp.command()
    assert S.to_section(ctrl, 10, cmd)
    m, d = ctrl.model, ctrl.data
    N = S.stride_steps(ctrl)
    S.advance(ctrl, 6 * N - int(round(STEADY_S / ctrl.sim_dt)), cmd)     # push at mid-stance, as in Paper_runs
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    m.vis.quality.shadowsize = 4096
    floor_mat = m.geom_matid[m.geom("floor").id]
    for g in range(m.ngeom):                                 # see-through robot, so the arrows stay visible
        if m.geom_bodyid[g] != 0:
            m.geom_rgba[g, 3] = 0.45
            if m.geom_matid[g] >= 0 and m.geom_matid[g] != floor_mat:
                m.mat_rgba[m.geom_matid[g], 3] = 0.45
    ren = mujoco.Renderer(m, H, W)
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 1.4, 95.0, -10.0
    opt = mujoco.MjvOption()
    feet, floor = list(ctrl.st.foot_geoms_idx), m.geom("floor").id
    base_id = ctrl.st.base_idx
    BW = float(m.body_subtreemass[base_id]) * 9.81
    V = vpp_b(ctrl)
    frames, every = [], int(round(FRAME_DT / ctrl.sim_dt))
    t_push = d.time + STEADY_S
    cam_x = [d.qpos[0]]

    def cb(m_, d_, c):
        if c.n_step % every:
            return
        F, P = contact_forces(m_, d_, feet, floor)
        x = c.st.mpc_state_centroidal(c.params["I_body"], c.params["com_b"])
        vpp = d_.qpos[:3] + V @ rot_z(x[5]).T
        cam_x[0] += 0.15 * (d_.qpos[0] - cam_x[0])            # smooth camera follow
        cam.lookat[:] = [cam_x[0], d_.qpos[1], 0.22]
        ren.update_scene(d_, cam, opt)
        scn = ren.scene
        for i in range(4):
            col = FORE if i < 2 else HIND
            add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, (1.0, 0.85, 0.1, 1.0), pos=vpp[i], size=[0.018, 0, 0])
            if F[i, 2] < 5.0:
                continue
            p = P[i].copy()
            u = F[i] / np.linalg.norm(F[i])
            add_geom(scn, mujoco.mjtGeom.mjGEOM_ARROW, col, p, p + F[i] / BW * SCALE, width=0.016)
            top = p + u * (vpp[i, 2] + 0.12 - p[2]) / max(u[2], 0.2)     # force line, up past the VPP height
            add_geom(scn, mujoco.mjtGeom.mjGEOM_LINE, (*col[:3], 0.9), p, top, width=3.0)
        if d_.xfrc_applied[base_id, 0] > 0:
            b0 = d_.xipos[base_id]
            add_geom(scn, mujoco.mjtGeom.mjGEOM_ARROW, (0.1, 0.7, 0.2, 1.0), b0 - [0.45, 0, 0], b0 - [0.2, 0, 0],
                     width=0.025)
        img = ren.render()[:, :, ::-1].copy()
        t = d_.time - t_push
        vx = x[6] * np.cos(x[5]) + x[7] * np.sin(x[5])
        put(img, f"{LABEL[key]}", (30, 55), 1.4)
        put(img, f"t = {t:+.2f} s    forward velocity = {vx:.2f} m/s   (command 0.50)", (30, 100), 0.8)
        if 0 <= t < PUSH_T:
            put(img, f"push {PUSH_F:.0f} N", (30, 145), 1.0, (90, 230, 90))
        legend(img)
        frames.append((t, img))

    S.advance(ctrl, int(round(STEADY_S / ctrl.sim_dt)), cmd, callbacks=[cb])
    d.xfrc_applied[base_id, :3] = rot_z(ctrl.st.mpc_state_centroidal(ctrl.params["I_body"],
                                                                     ctrl.params["com_b"])[5]) @ [PUSH_F, 0, 0]
    S.advance(ctrl, int(round(PUSH_T / ctrl.sim_dt)), cmd, callbacks=[cb])
    d.xfrc_applied[base_id, :] = 0.0
    S.advance(ctrl, int(round((AFTER_S - PUSH_T) / ctrl.sim_dt)), cmd, callbacks=[cb])
    ren.close()
    return frames


def put(img, text, org, scale, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 6, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def legend(img):
    y = H - 30
    items = [("fore GRF", FORE), ("hind GRF", HIND), ("VPP", (1.0, 0.85, 0.1, 1))]
    x = 30
    for text, c in items:
        bgr = tuple(int(255 * v) for v in c[2::-1])
        cv2.circle(img, (x + 8, y - 8), 9, bgr, -1, cv2.LINE_AA)
        put(img, text, (x + 25, y), 0.7)
        x += 200


def write(path, imgs, fps):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (imgs[0].shape[1], imgs[0].shape[0]))
    for im in imgs:
        vw.write(im)
    vw.release()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    clips = {}
    for key in ("raibert", "vpp_mpc"):
        fr = record(key)
        steady = [im for t, im in fr if t < 0]
        push = [im for t, im in fr if t >= -0.5]
        clips[key] = (steady, push)
        write(OUT / f"{key}_steady.mp4", steady[::4], 25)
        write(OUT / f"{key}_steady_slow.mp4", steady, 25)
        write(OUT / f"{key}_push.mp4", push[::4], 25)
        write(OUT / f"{key}_push_slow.mp4", push, 25)
        print(key, len(fr), "frames")
    for j, name in ((0, "steady"), (1, "push")):
        a, b = clips["raibert"][j], clips["vpp_mpc"][j]
        n = min(len(a), len(b))
        both = [cv2.resize(np.hstack([a[i], b[i]]), (1920, 540)) for i in range(n)]
        write(OUT / f"compare_{name}_slow.mp4", both, 25)
    print("saved to", OUT)
