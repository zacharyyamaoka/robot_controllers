# Real-leg speed sweep (sim only): how the five-bar's trajectory controllers track the legs the pick loop flies

Written 2026-12-02, **before any result was seen**; the definition below is frozen. Anything changed after the
first result is listed at the bottom under "Changes after results", with the reason.

Zach, 2026-12-02, on the compliant trajectory controller: *"we'll have to make sure that we also are able to do like
our speed sweeps on it and it tracks with low error"*, *"make sure we're going from 0.1 to 1"*.

WHY this study and not §9.11.6's: the contract's sweep runs the bench's own legs at 25-100 % of each joint's
**rated** speed. The real pick legs peak at only 2-6 % of rated (three-gates lane, `pick_leg_tracking_1202`), and
re-timed to 25-100 % of rated they last a few 20 ms ticks or saturate the drives, so that sweep says little about
the legs the arm flies. This one replays the **real commanded legs** and scales them around the speed they were
flown at (1.0 = as flown).

Nothing here touches hardware: it reads run folders (read-only) and runs the MuJoCo five-bar twin
(`bam_fivebar` plant) only.

Code: `src/robot_controllers/bench/real_leg_sweep.py`; legs: `data/real_leg_sweep/real_legs_1202.npz` (cut once
from the run folders by `robot-controllers legsweep --export-legs`, which needs /archive; everything else reads only
this file); run, from the repo root, middle rung then the full sweep with 2 workers:
`uv run --frozen --extra test robot-controllers legsweep --stage both --workers 2`. Ledgers
`results/real_leg_sweep/results.middle.json` and `results/real_leg_sweep/results.json`; the rows stream to
`results/real_leg_sweep/runs/<run_id>/rows.<stage>.jsonl` (git-ignored; resumable with `--run-id`). No trace
sidecar. Report: `python docs/build_real_leg_sweep_report.py`.

## Legs

- **Which**: every leg of `/archive/datasets/three_gates/pick_leg_tracking_1202/part1_real_legs.json` with
  `named_run` true and `kind` not `hold`: the 129 legs of runs 094656, 103814, 175245, 182130 (31 park_to_hover,
  28 descent, 8 lift, 23 retreat, 36 to_park, 1 drop_turn, 2 ready_transfer). Groups are the dataset's `kind`.
- **The command** (as `part1_real_legs.py` reads it), from the run folder
  `/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real/pick_loop_full_arm_repick_real_<run>/`:
  - ticks and J2, C1 = `timeline_command.npz[<move_key>]` columns 0, 1, 2 (the command **as sent**: the plan one
    20 ms tick ahead; a constant shift of the leg's own clock, so the leg's shape is the plan's);
  - J1 = `j1.npz` `target_rad` at the nearest sample, used only when it is within 15 ms of the tick; a leg's
    leading ticks without one take the leg's first matched target (see "Changes" below);
  - W1-W3 = `wrist_timeline.npz` `W<k>_cmd_board_rad`, linearly interpolated to the tick, through the run's own
    homed map `pick_loop.json` `maps.wrist[k]`: sign · (board − zero_board_rad) + joint_at_zero_rad.
  - Time = tick − first tick; a tick within 0.1 ms of the previous one is dropped.
- **Arm → bench convention** (CONTRACT §9.11.4): j1 = J1; j2 = J2 − 90°; c1 = C1 − 137.45861811322055°, plus the
  multiple of 360° that puts it in the model's c1 range; w1-w3 = the wrist joints above.
  Verified before the study (scratch check, then a committed test on a fixture): at R1's grasp (175245, t 1074.3427 s)
  the converted q gives the bench tool site (−0.2905, −0.0827, −0.5603) m against §9.11.4's (−0.2904, −0.0827,
  −0.5605); on two real legs of 175245 (grasp→lift, park→hover; command and measured, 224 samples) the bench site
  plus one fixed hand-frame offset reproduces the twin's claw TCP (`full_arm_pan.fk`, what the dataset's TCP numbers
  use) to 0.19 mm RMS, 0.41 mm max after one rigid frame change. The fitted offset
  (`CLAW_OFFSET_IN_SITE_M`, 86.7 mm) is what turns the bench site into the claw centre for the comparison with the
  real arm.
- **Dropped legs** (each with its reason in the ledger): the move key missing from either timeline; fewer than 3
  ticks; any J1 or wrist sample missing (NaN after the 15 ms / interpolation rules); any sample outside the model's
  joint range (`load_model(nominal=True).jnt_range`); the loop not closing (non-finite tool position).
- **The trajectory** given to the controllers: positions = the converted samples; velocities = `np.gradient(q, t)`;
  accelerations = `np.gradient(q̇, t)`; effort = `FivebarFeedforward("rigid_body")(q, q̇, q̈)`.

## Speed

- **Fractions** `(0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)` of the speed the leg was flown at: t / p, q̇ · p, q̈ · p²,
  positions unchanged, effort refilled by the rigid-body model. 1.0 = as flown.
- For each leg and fraction the ledger records each joint's peak speed as **% of rated** (peak |Δq / Δt| over
  consecutive samples, the dataset's rule, × p, ÷ `RATED_SPEED_RAD_S` of `bench/touch_sweep.py`: 1920 °/s j1, j2,
  c1; 1896 °/s w1-w3).

## Controllers (all `LayoutController`, §9.11.5's layout with the calibrated lookahead `TOUCH_LOOKAHEAD_MS`)

- **(a) `jtc_deployed`**: the plain `JointTrajectory`, the deployed board gains.
- **(b) `plain`**: `CompliantJointTrajectory.plain(leg)`, no stiffness, damping or max_effort column.
- **(c) `soft_z_07`**, **descent legs only** (kind `descent`, the `hover-grasp (slow)` legs, which end in a
  vertical descent): `bench.touch.banded_message(leg, "soft_z_07", t_B, z_joints_at(final q))`, t_B = the first
  sample time after which the reference tool site stays within 25 mm (3-D) of its final position (the sweep's
  `sweep_band_s` rule), the 60 ms ramp before it, stiffness × 0.7 and damping × √0.7 on the lever-rule joints.
  Free space (no belt). The ledger records how vertical each descent's last 25 mm is (horizontal / vertical travel).
- Every episode: `TOUCH_TIMING` (50 Hz host, the ladder's bus), seed 0, the five-bar twin, start at the leg's first
  sample, duration = the leg + 0.5 s.

## Metrics (per episode)

"In motion" = the host ticks whose sent time is ≤ the leg's end. Measured values are the plant samples
interpolated to the tick's sent time; the reference is the log's `ref_position` at that tick.

- `tool_p95_mm`, `tool_rms_mm`: 3-D error of the bench **tool site**, in motion.
- `claw_p95_mm`, `claw_rms_mm`: the same at the **claw centre** (site + R_site · `CLAW_OFFSET_IN_SITE_M`), the point
  the real arm's numbers use.
- `stop_mm`, `claw_stop_mm`: tool-site / claw-centre error 0.3 s after the leg's end, against the leg's final
  reference (plant sample nearest end + 0.3 s).
- `joint_p95_deg.<joint>` and `joint_p95_deg_max`: |reference − measured| per joint, p95 in motion, degrees.
- `cap_share`: the share of plant samples up to the leg's end at which any drive is at its torque cap.
- `leg_ticks`: host ticks in motion; `leg_s`: the leg's duration.
- `peak_pct_rated.<joint>`: as above.
- Descent rows also: `outside_band_p95_mm` (`touch_sweep.tool_p95_outside_band_mm`: sent time < t_B − 0.06 s),
  `inside_band_p95_mm` (tool site, sent time ≥ t_B − 0.06 s and ≤ the leg's end), `rest_above_plan_mm` = 1000 ·
  (mean tool-site z over the episode's last 0.1 s − the final reference z), signed, positive = resting above the plan.

**Flags** (rows kept in the ledger, kept out of the medians): `saturated` = `cap_share` > 0.05; `too_short` =
`leg_ticks` < 10; `diverged` = a `diverged` event.

## Gates and comparisons

- **G-parity**: (b)'s commands equal (a)'s exactly at every host tick on every leg at every fraction
  (`touch_sweep.command_mismatch_ticks` = 0). Pass/fail; counted over all rows, flagged or not.
- **G-track** (a comparison, not pass/fail): at 1.0, (a)'s median `claw_rms_mm` and `claw_stop_mm` over the legs
  replayed, beside the real arm's median TCP RMS and end error on the same legs (from the dataset; over all 129: 4.46
  mm and 1.49 mm). Caveats carried with it: the real numbers are measured against the as-sent command including the
  settle; the bench's are the in-motion RMS and the error 0.3 s after the end.
- **G-band** (descents): (c)'s `outside_band_p95_mm` ≤ 1.10 × (a)'s on the same leg and fraction; reported per
  fraction as a pass count, plus (c)'s `inside_band_p95_mm` and `rest_above_plan_mm` beside (a)'s.

## Aggregates

Per fraction × controller, and per fraction × controller × group: the number of rows, flagged counts, and the
median and p95 across legs of each metric over the unflagged rows.

## Procedure

1. Middle rung: 5 legs (the first of each of the five largest groups) × fractions (0.1, 1.0, 2.0) × the
   controllers, end to end; look at parity, 0.1 vs 1.0, durations.
2. Full run: every surviving leg × 7 fractions, at most 2 worker processes under `taskset -c 2-5,16,17`, inside a
   `systemd-run --user --scope -p MemoryMax=...` scope, rows streamed to a JSONL file as they finish.
3. Ledger (< 2 MB) and the HTML report from it.

## Changes after results

None after results. One change before any result, after the first load: every one of the 129 legs failed the
"J1 sample missing" rule because `j1.npz` is logged from each move's **second** tick (its first tick has no J1
sample within 15 ms: 14-17 ms away). Rule added: a leg's leading ticks with no J1 sample take the leg's first
matched J1 target; a J1 gap anywhere else still drops the leg.

After the middle rung (local, 5 legs × 0.1/1/2; numbers in `results/real_leg_sweep/results.middle.json`), no
change to the definition. Change of where it runs (dispatcher, 2026-12-02: the workstation ran out of memory and the
local full run was killed at 50 of 903 groups): the legs are stored in the repo's leg file as float32 (time and the six
bench joints; within 1 µs and 0.5 µrad of the run folders' float64, checked by a test) so the sweep runs anywhere.
