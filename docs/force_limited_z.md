# Force-limited Z: an exploration beside the frozen touch ladder (2026-12-02)

Written and committed **before anything ran**. Code: `src/robot_controllers/bench/touch_explore.py`, tests
`tests/test_touch_explore.py`, ledger `results/force_limited_z/results.json`, traces
`results/force_limited_z/traces_compare.npz`, viewer `docs/touch_traces_to_rerun.py`, report
`reports/force-limited-z-2026-12-02.html`. The frozen study (`bench/touch.py`, CONTRACT amendment 9 §9.6 / §9.11,
ledger `results/touch/results.json`) is reused and not changed: its poses, scenes, band, contact law, host and bus,
watch (`watch_lift`), lookahead layout, IK, metrics and gates are imported from it.

Zach, 2026-12-02: *"you'd be a spring almost going down, and then at a certain point, if it doesn't move, then I would
just stop pushing ... position slip ... maximum force basically on the spring"*; *"I would start to decelerate slightly
as I go in"*; *"if you just drop and the gearbox is limp, then what happens"*; *"if you're going slow, shouldn't you
have feed forward that should basically run for a lot of that stuff?"*

## What round 2 found (the reason for this study)

The controller as deployed is safe to a 50 mm/s touch, softening the vertical gains to 70 % in the band to 100 mm/s,
nothing at 200 mm/s; the limit is a wrist gearbox (rated 1.05 N·m against 18 N·m on the big drives); softer gains stop
short of the planned height because the feed-forward used (`rigid_body`) has no friction term.

## Shared pieces (all from `bench/touch.py`, unchanged)

- Poses R1-R3 (`touch_pose`), z joints (`z_joints(pose)`: R1 j2, c1; R2 and R3 j1, j2, c1, w1), the band top t_B
  (`band_time_s(v)`: the reference crosses planned surface + 25 mm), the ramp λ(t) (`ramp_share`: 0 until t_B − 60 ms,
  linear to 1 at t_B, 1 after) and f_s(t) = 1 − (1 − s)·λ(t).
- kp, kd, cap = `fivebar_board_config()` (deployed). Scenes `free`, `belt`, `item_early` (belt contact stiffness 20
  N/mm, damping as §9.6; the item rigid-by-the-same-law, 20 mm taller than planned). `TOUCH_TIMING` (50 Hz host,
  5.5 ms command delay, 1.5 ms reply delay), seed 0, `FivebarPlant` (4 kHz physics and boards).
- Every episode runs the round-2 lookahead layout (`touch_controller_spec`, the board-gains layout with the calibrated
  bus-delay lookahead and the secant; feed-forward = the trajectory's effort column).
- Reactions `none` and `watch_lift` (`WatchLiftReaction`: the real contact watch, then hold 0.2 s and lift 30 mm with a
  plain trajectory at deployed gains). Free has no reaction (`none`).
- Gear torque τ_gear = τ_motor − rotor inertia · q̈ (`metrics/gear.py`), gear load = |τ_gear| / the drive's rated
  torque (`FIVEBAR_GEAR_RATINGS`: j1, j2, c1 18 N·m; w1-w3 1.05 N·m).
- "Tip height" = the claw tip sphere's lowest point (`touch.tip_z_m(q, tool_z)`). The tip Jacobian row
  L = ∂z_tip/∂q (6 drives, central differences 1e-6 rad) at the pose's `grasp_q` ("the reference pose").
- K_z = 1 / (L K_q⁻¹ Lᵀ), K_q = diag(deployed kp) over all six drives: the tip's vertical stiffness the boards give at
  the reference pose (measured before the run: R1 0.55, R2 1.51, R3 1.10 N/mm).

## The approach profiles

- `cruise` (the frozen one, `touch.descent_segments`): hold 0.2 s at hover (G + 50 mm); quintic blend 0 → v over 25 mm
  to the band top; cruise at v to the planned surface G; blend v → 0 over 10 mm to G − 10 mm (aim 10 mm below); hold
  0.5 s.
- `decel`: hold 0.2 s at hover; the same blend 0 → v over 25 mm to the band top (so t_B is the same); then one quintic
  rest-ending blend v → 0 over the 25 mm band to **G exactly** (duration 2·0.025/v); hold 0.5 s. WHY: Zach's "I would
  start to decelerate slightly as I go in". It does not aim below the surface (the brief: "slowing to rest exactly at
  the planned surface").

The nominal for both: the frozen IK and sampling (4 ms), q̇ = J⁻¹(ṗ, 0), q̈ = np.gradient, effort = the
feed-forward model below.

## The feed-forwards

- `rigid_body`: the frozen study's effort column (`FivebarFeedforward("rigid_body")`: gravity, inertia, Coriolis,
  viscous).
- `rigid_body_coulomb`: the same nominal with the effort column refilled by `FivebarFeedforward("rigid_body_coulomb")`
  (+ each drive's nominal Coulomb friction · tanh(q̇_ref / 0.01 rad/s)). WHY: Zach's "if you're going slow, shouldn't
  you have feed forward that should basically run for a lot of that stuff?". The lift after a watch trip keeps the
  frozen `rigid_body` effort (it is the real back-out).

## The controllers

| id | display name | definition |
|---|---|---|
| `stiff_today` | Stiff (today's gains) | the plain nominal (round 2's `jtc_deployed`) |
| `soft_z_07` | Soft Z x0.7 near contact | z joints: stiffness kp·f_0.7, damping kd·√f_0.7; others NaN (round 2's) |
| `soft_z_05` | Soft Z x0.5 near contact | as `soft_z_07` with s = 0.5 (round 2's) |
| `limp_z` | Limp Z near contact (damping and feed-forward only) | z joints: stiffness kp·f_0 (ramps to 0 over the 60 ms before t_B, 0 after), damping kd (the deployed value, explicit); others NaN |
| `torque_limit_z_5`, `torque_limit_z_10` | Force-limited Z, 5 / 10 N (torque limit on the boards) | gains unchanged (no stiffness or damping column); max_effort column on all six drives: cap_i + λ(t)·(b_i(t) − cap_i), b_i(t) = min(cap_i, \|effort_i(t)\| + coulomb_i + \|L_i\|·F_max), F_max = 5 / 10 N |
| `position_slip_z_5`, `position_slip_z_10` | Position slip, 5 / 10 N (the host pulls the target back) | gains unchanged; the plain nominal; a host-side filter on the command (below) |

- `torque_limit`: effort_i(t) is the message's own effort column at that sample (the variant's feed-forward), coulomb_i
  `FIVEBAR_TRUTH.coulomb_nm` (the nominal model's: 0.70, 0.593, 0.621, 0.041, 0.066, 0.061 N·m). The column is a
  `CompliantJointTrajectory` max_effort; the board applies min(its cap, the cell) to |τ| (a symmetric limit). WHY this
  rule: the brief's "the spring is as stiff as today until the tool would push harder than F_max, then the boards
  saturate". **Recorded before the run** (a static check at the grasp, not a result): at R1-R3 the gravity
  feed-forward and the torque a downward press adds have opposite signs on every drive with a lever, so a press first
  *lowers* |τ|; a symmetric cap of |g| + friction + |L|·F_max then binds only when |g − L·F| reaches it, i.e. at a far
  larger force. The ledger carries this as `definition.torque_limit.static_bind_force_n` (per pose and drive, F at which
  |g_i − L_i F| = b_i for a static press with gravity feed-forward; the smallest over drives is the force the limiter
  would actually hold). The run measures what happens dynamically.
- `position_slip`: on every host tick whose wake ≥ t_B (trajectory time; the input starts at 0) until a reaction
  replaces the input, after the controller's tick and before the write: q_meas = the joints of the state the host read
  this tick (bus delay included); z_meas = tip height at q_meas; z_cmd = tip height at the command's positions;
  e_max = F_max / K_z (pose's K_z). If z_cmd < z_meas − e_max ("clipped"): move the command's positions of the z joints
  up along z by damped least squares on L restricted to the z joints at the commanded q (Δq_z = L_zᵀ δ / (L_z L_zᵀ +
  1e-6), δ = (z_meas − e_max) − z_cmd, up to 3 Newton steps until |z_cmd − (z_meas − e_max)| < 0.01 mm), and set the
  command's velocity of those joints to 0. After 5 clipped ticks in a row it **latches**: from then on every tick sends
  the slipped positions of the latching tick (all six joints) with velocity 0 on all joints (feed-forward, gains and
  caps as the controller sent them), until a reaction replaces the input. WHY: Zach's "if it doesn't move, then I would
  just stop pushing ... position slip ... maximum force basically on the spring": CRISP's error clip applied to z. The
  commanded positions actually sent are recorded (the log's `cmd_position` is the controller's, before the filter).

## Variants and the enumeration (exact)

A variant is (controller, feed-forward, profile), id `f"{controller}|{ff}|{profile}"`. 17 variants:

- `rigid_body`, `cruise`: all 8 controllers;
- `rigid_body_coulomb`, `cruise`: `stiff_today`, `soft_z_07`, `soft_z_05`, `torque_limit_z_10`, `position_slip_z_10`;
- `rigid_body`, `decel`: `stiff_today`, `soft_z_07`, `torque_limit_z_10`, `position_slip_z_10`.

`ExploreEpisode(controller, ff, profile, scene, speed_mm_s, pose, reaction)`, key
`f"{controller}|{ff}|{profile}|{scene}|{speed:g}mm/s|{'-' if free else '20N/mm'}|{pose}|{reaction}"`, `episodes()`
in the order variant → scene (free, belt, item_early) → pose (R1-R3) → speed (50, 100, 200 mm/s) → reaction (free:
none; belt, item_early: none, watch_lift). Per variant 9 + 18 + 18 = 45; **17 × 45 = 765 episodes**. Belt stiffness
20 N/mm only.

## Metrics

Every row: round 2's `touch_row` metrics (first_hit_peak_n, press_peak_n, touch_speed_mm_s, overtravel_mm,
gear_peak_nm.* and gear_load_ratio.* per drive, gear_load_ratio_max, gear_momentary_ratio_max, cap_hold_s.* and
cap_hold_max_s, force_release_s, tool_p95_mm, tracking_p95_deg), with:

- `reach_error_mm` (free): 1000·(mean tool z over the last 0.1 s of the nominal − the nominal's final tool z); the
  planned end is G − 10 mm for `cruise` and G for `decel`.
- `belt_gap_mm` (belt): min tip height − the planned surface over [t_B, the nominal's end].
- `press_over_fmax_n` (the limited controllers): press_peak_n − F_max (None for the others, and without a press).
- `torque_rate_rms_nm_s.<drive>` and `torque_rate_rms_nm_s` (max over drives): the RMS of the applied torque's rate
  Δτ/Δt over the 4 kHz board samples in [anchor − 0.05 s, anchor + 0.5 s], anchor = the first touch or the planned
  contact time (chatter).
- `slip_clipped_ticks`, `slip_latched_t` (position slip only).

## Gates and headline

Round 2's gates, imported (`touch.G2`, `touch.G2B`, `touch.G3`, `g1_gate`, `g1b_gate`), with G1 and G1b **relative to
`stiff_today` with the same feed-forward and profile** at the same pose and speed. G1 is reported, not in the
headline. Headline per variant: the highest speed s in (50, 100, 200 mm/s) such that at s and every lower listed
speed, for every pose, the free row passes G1b, the belt `watch_lift` row passes G2 and G2b, and the item_early
`watch_lift` row passes G3; None when 50 fails. `limiting`: at the lowest failing speed the first failing check in the
order G1b, G2b, G2 (first hit, gear load), G3 (press, gear load, cap hold), poses R1 → R3, with the drive (argmax of
gear_load_ratio.* or cap_hold_s.*).

## Middle rung (30 episodes, before the full run)

item_early 100 mm/s R2 `watch_lift` for all 17 variants; free 100 mm/s R1 for `stiff_today` (both feed-forwards),
`soft_z_05` (both), `limp_z`, `position_slip_z_5`; belt 100 mm/s R2 `watch_lift` for `stiff_today` (cruise and decel),
`limp_z`, `torque_limit_z_10`, `position_slip_z_10` (rigid_body); belt 50 mm/s R1 `none` and item_early 200 mm/s R2
`watch_lift` for `stiff_today` (rigid_body, cruise). Checks: free-flight force zero; `stiff_today|rigid_body|cruise`
equals round 2's `jtc_deployed` rows (results/touch/results.json); the force-limited press near F_max; `limp_z`'s first
hit with almost no press; friction feed-forward shrinks the reach error.

## Traces (for the viewer and the report)

Scenes belt and item_early, 100 and 200 mm/s, R1 and R2, both reactions, `rigid_body` `cruise`, all 8 controllers,
plus `soft_z_07` and `torque_limit_z_10` with `rigid_body_coulomb`: 16 cases × 10 = 160 runs. From 0.3 s before to
0.9 s after the planned contact time, float32, at 1 kHz (500 Hz if 1 kHz does not fit in 4 MB; the README says which):
time from touch (ms); contact force (N: magnitude and vertical); tip height and commanded tip height above the planned
surface (mm); per drive commanded torque (N·m: the board's applied τ after its cap), feed-forward torque, felt torque
(= gear torque), gear load (felt / rated), at-cap flag, position error (commanded − measured, degrees); the worst gear
load and its drive. One file `results/force_limited_z/traces_compare.npz`, with `traces_compare.README.md`.

## Run

3 workers, rows streamed to a JSONL file as they finish (resumable), the ledger assembled from it; ledger under 2 MB,
floats at 6 significant digits.

## Changes after the middle rung (said here, not hidden)

The middle rung (30 episodes, 2026-12-02) ran with the definition above unchanged. Two additions followed, neither
changes a controller, a gate or the headline:

1. **`press_settled_n`** (diagnostic, not gated): the median |F| over [touch + 0.3 s, touch + 0.5 s] (None without a
   touch). WHY: `press_peak_n` (the frozen metric) peaks while the first hit still rings down, so it cannot show
   whether a force-limited controller's spring settles near F_max; under `watch_lift` the window may already hold the
   back-out's hold, under `none` it is the settled press.
2. **Traces at 500 Hz, float32 rounded to 13 mantissa bits** (~4 significant digits, as the frozen study's traces):
   measured on the middle rung's 15 traces, 160 traces are 12.5 MB at 1 kHz, 5.9 MB at 500 Hz, 3.3 MB at 500 Hz with
   the rounding; the brief's limit is 4 MB.
