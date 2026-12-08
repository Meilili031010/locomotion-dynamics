run_<ctrl>.csv: Paper_runs.py, 2 ms samples, 4 steady strides, push (push>0), 8 strides. World frame, SI units.
  F/P: measured contact force on the foot and contact point; Fp: MPC force; con: scheduled contact;
  tau/qd: joint torque and velocity; thigh/knee/foot: positions; vpp: VPP positions; x: CoM state (MPC).
  push onset times [s]: {'raibert': 7.625000000000881, 'vpp': 7.625000000000881, 'vpp_mpc': 7.625000000000881}
startup_<ctrl>.csv: from t=0 (stand 0.5 s, command ramp 1 s), 2 ms samples.
tables.json: all numbers in the tables (also Floquet: matrix A, eigenvectors).
