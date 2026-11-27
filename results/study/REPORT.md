# Go2 trot: Raibert, fixed pivot, MLE pivot and EM-MPC

![summary](summary.png)

## Main result

All methods can produce a stable trot, but **no pivot method clearly beat a well-tuned Raibert controller**.

- **Energy:** the best pivot run is 0.5% below Raibert (CoT 0.628 vs 0.631), which is too small to claim as a gain.
- **Stability:** oscillating pivot + foot + MPC has the smallest multiplier (0.23 vs 0.31), but costs 9% more energy, walks slower, and the gain shrinks when the Raibert gain changes (0.23 → 0.30 at k = 0.09).
- **ROA:** no pivot method gave a consistent improvement.
- **EM vs MLE:** EM has lower CoT in 44 of 47 matched configurations, but the median difference is only 0.008 (about 1%). Stability is the same.

## Setup

- Go2 in MuJoCo, 1 ms step, 25 ms MPC, trot period 0.5 s, nominal command 0.5 m/s.
- **Floquet multipliers:** one-stride return map at mid-stance on 9 body coordinates (height, roll, pitch, CoM velocity, angular velocity). Fitted from random antithetic pushes, with a 5–95% bootstrap interval. Grid: 20 push pairs. Finalists: 60 pairs.
- **Velocity tracking:** mean error over 8 strides, at 6 commands: vx = 0.25, 0.5, 0.8, 1.0; (0.5, vy 0.15); (0.4, wz 0.5).
- **ROA:** pushes applied at mid-stance in 12 directions, increased until the first failure (steps of 0.25 m/s or 1 rad/s). A push counts as recovered if body state returns near the cycle within 20 strides.
- **Adaptive pivots:** learn for 44 strides, then the parameters are frozen for all measurements.

## Results for the finalists

| method | ρ [5–95%] | vx at 0.5 cmd | CoT | mean \|vx err\| | falls (of 6 cmds) | ROA v mean / min (m/s) | ROA ω mean / min (rad/s) |
|---|---|---|---|---|---|---|---|
| Raibert k=0.03 | 0.386 [0.36, 0.41] | 0.443 | 0.637 | 0.054 | 0 | 1.69 / 0.75 | 9.3 / 6.0 |
| **Raibert k=0.09** | 0.314 [0.30, 0.35] | 0.444 | **0.631** | 0.054 | 0 | 1.44 / 0.75 | 8.2 / 3.0 |
| Raibert k=0.17 | 0.320 [0.31, 0.33] | 0.445 | 0.644 | 0.053 | 0 | 1.25 / 0.50 | 8.7 / 5.0 |
| LIPM k=√(h/g) | 0.326 [0.32, 0.34] | 0.445 | 0.643 | 0.053 | 0 | 1.25 / 0.50 | 9.2 / 6.0 |
| Pivot below ground, foot | 0.324 [0.32, 0.35] | 0.445 | 0.632 | 0.053 | 0 | 1.42 / 0.50 | 9.1 / 6.0 |
| Pivot above CoM, foot | 0.326 [0.32, 0.33] | 0.444 | 0.653 | 0.054 | 0 | 1.38 / 0.50 | 8.4 / 5.0 |
| Pivot above CoM, foot + MPC | 0.304 [0.29, 0.32] | 0.461 | 0.776 | 0.036 | 1 | 1.29 / 0.25 | 7.4 / 3.0 |
| Pivot below ground, foot + MPC (unreliable fit, R² 0.40) | 0.733 [0.18, 0.86] | 0.523 | 1.018 | 0.025 | 0 | 1.00 / 0.25 | 6.8 / 1.0 |
| MLE Gaussian, MPC | 0.341 [0.32, 0.39] | 0.438 | 0.664 | 0.058 | 0 | 1.29 / 0.50 | 8.7 / 3.0 |
| MLE Gaussian, foot + MPC | 0.299 [0.24, 0.32] | 0.455 | 0.792 | 0.052 | 1 | 1.15 / 0.50 | 8.5 / 4.0 |
| MLE oscillating, MPC | 0.316 [0.31, 0.32] | 0.440 | 0.677 | 0.057 | 0 | 1.48 / 0.50 | 8.9 / 6.0 |
| MLE oscillating, foot + MPC | 0.234 [0.23, 0.25] | 0.426 | 0.750 | 0.064 | 1 | 1.44 / 0.50 | 9.2 / 4.0 |
| EM Gaussian, MPC | 0.396 [0.38, 0.41] | 0.441 | 0.638 | 0.057 | 0 | 1.27 / 0.50 | 8.8 / 6.0 |
| EM oscillating, MPC | 0.399 [0.39, 0.42] | 0.441 | 0.640 | 0.057 | 0 | 1.38 / 0.50 | 8.8 / 6.0 |
| EM oscillating, foot + MPC | 0.231 [0.22, 0.24] | 0.426 | 0.688 | 0.077 | 0 | 1.42 / 0.50 | 10.0 / 6.0 |

The mean |vx err| averages only the commands where the robot did not fall.

## Per task

1. **Raibert / LIPM.** Stable for k = 0 to 0.35, falls at k = 0.40. ρ stays within 0.32–0.45, and CoT is lowest at k = 0.09. The LIPM gain (about 0.166) is not distinguishable from the best hand-picked gains on ρ.
2. **Fixed pivot (455 configurations, 265 stable).** Full-gain foothold feedback often falls: planned force tilt times pivot height makes a strong loop between foothold and MPC. With low gain (gain × height = 0.05 m) it is stable but acts almost like Raibert.
3. **MLE (72 configurations, 47 stable).** The learned pivot has a median std of about 2.5 cm. In 5 of 50 walking runs, lateral std reached the 15 cm limit, so a single pivot does not always describe the forces.
4. **EM with MPC (72 configurations, 48 stable).** Similar to MLE, with slightly lower energy. The parameters settle (median change 0.005 m over the last updates).

## Limits of these results

- Pivot grids use a base Raibert gain of 0.17. I reran the 11 pivot finalists at k = 0.09 (`k009.jsonl`) for Floquet, tracking and CoT only; the ROA and sweep were not repeated.
- Best-of-grid selection favors lucky configurations; the refined run of one "best" fixed pivot went from ρ = 0.18 to 0.73.
- The 9-D Floquet fit excludes leg states. A full-state finite difference was rejected because it was not stable against step size.
- ROA uses two 2-D slices, one gait phase, and 12 directions, so it is a coarse estimate.
- Every controller undershoots the speed command by about 0.05 m/s. Speeds were not matched before comparing CoT.
- Simulation only, flat ground, friction 0.4, one nominal speed for the grids. No comparison with dog force data was made.

## Reproduce

Run from `src/` with the `unitree_py310` environment:

```bash
python Study.py raibert
python Study.py pivot
python Study.py mle
python Study.py em
python Study.py finalists
python Study.py roa
```

Raw results are the `.jsonl` files in this folder. Code: `src/Pivot.py`, `src/Stability.py`, `src/Study.py`, `src/Study_figure.py`.
