# robot_controllers — build contract (v1, frozen 2026-11-12; amendment 1 the same day)

Zach, 2026-11-12: *"controllers are just black boxes ... grouped by their like input and output messages. if they
are the same types then they are the same black box ... a w&B project for each controller type ... a bunch of
different inputs. they can be a rung. simplest could be like free space motion, more complex is like impact into a
conveyor belt, one that requires rapid replanning ... compare like doing impedance control ON moteus vs on the
computer ... evaluate their performance ... and also their cost (how much computation time) ... for a given input
type we can basically know like what is the ideal controller we should be using!"*

This file is the seam the build lanes share. Change it only as a barrier (alone, before dependent lanes run).

## 1. Layout and ownership

| Path | Owner | What |
|---|---|---|
| `src/robot_controllers/core.py`, `registry.py`, `bench/types.py`, `metrics/names.py`, this file | contract (frozen) | Box, Controller protocol, ControllerSpec, registry, EpisodeLog, Rung, Gate, RunResult, metric names |
| `src/robot_controllers/controllers/` | lane **controllers** | the built controllers named in `registry.py` |
| `src/robot_controllers/bench/{plant,board,arm,loop,rungs}.py` | lane **bench** | the planar-arm plant, the servo-board model, the host loop, the rung ladder |
| `src/robot_controllers/metrics/{timing,tracking,contact,health,cost,sequence,episode,summary}.py` | lane **metrics** | EpisodeLog → metrics dict; gates; per-box summary, Pareto, recommendation |
| `src/robot_controllers/tracking/` | lane **wandb** | one W&B project per box, runs, views, reports |
| `website/` | lane **site** | the robotcontrollers landing page + docs, generated from the registry and results JSON |
| `src/robot_controllers/bench/run.py`, `bench/cli.py`, `results/` | integration | run every built controller on every rung of its box, write results JSON |

Dependencies: core = numpy + robot_msgs. `bench` extra = MuJoCo 3.11.0. `tracking` extra = wandb 0.31.0,
wandb-workspaces 0.4.13, weave 0.54.1. `site` extra = matplotlib, pillow. **Lanes never add dependencies or
touch `pyproject.toml`/`uv.lock`; ask the dispatcher.** Run tests with
`env -u VIRTUAL_ENV uv run --frozen --directory /home/bam/robot_controllers --extra test pytest -q <files>`.

## 2. The controller contract (`core.py`)

- `Controller.tick(state: JointState, dt: float) -> (ServoCommand, Mapping[str, float])` — robot_msgs'
  `JointController`, unchanged. `status` ∈ running | done | aborted.
- Built as `Class(message, config)`; the config is a frozen dataclass whose fields are the controller's
  parameters (SI units, documented per field: the site prints them).
- Optional `replace_input(message)` (Replannable): the new message's t = 0 is the controller's "now".
- Optional `diagnostics() -> Mapping[str, float | str]` (SelfReport).
- The controller never stamps time; the loop sets `header.stamp`, `state_stamp`, `state_seq` on the command.
- Joint order: the command's `name` = the input's joint names; the state may carry more joints (select by name).

### Built controllers (registry targets)

| name | class | config | runs_on | law |
|---|---|---|---|---|
| `joint_trajectory_controller` | `controllers.joint_trajectory:JointTrajectoryController` | `JointTrajectoryConfig` | board | time-driven: own clock += dt, sample the trajectory (linear in position/velocity between samples, `JointTrajectory.joint_state_at`), hold the end; command position, velocity, feedforward = trajectory effort (or 0); stiffness/damping None (board gains). Late tick skips. `replace_input` restarts the clock at 0 on the new trajectory. Optional path tolerance → `aborted` + hold at measured (default off). |
| `tape_feeder` | `controllers.joint_trajectory:TapeFeeder` | `TapeFeederConfig` | board | index-driven: sample k = tick count × control_period, regardless of dt (bam_controllers v1); refuses `replace_input` (raises `NotReplannable`); `diagnostics()["schedule_slip_s"]` = elapsed dt sum − own clock. |
| `joint_impedance_board` | `controllers.joint_impedance:JointImpedanceController` | `JointImpedanceConfig(location="board")` | board | position/velocity = reference, `stiffness` = K, `damping` = D, feedforward = reference effort. |
| `joint_impedance_host` | same | `location="host"` | host | `stiffness` = 0, `damping` = 0, `position` = NaN, feedforward = K(q_ref − q) + D(qd_ref − qd) + effort_ref, from the measured state. |
| `joint_impedance_host_spring` | same | `location="host_spring"` | split | `stiffness` = 0, `damping` = D, `position` = NaN, `velocity` = qd_ref, feedforward = K(q_ref − q) + effort_ref. |

`JointImpedanceConfig`: `location`, `stiffness_nm_rad` (per joint or scalar, default (40, 25)), `damping_ratio`
(0.8), `inertia_kg_m2` (the per-joint inertia the damping is designed on, default (0.10, 0.03): D = 2ζ√(K·I)),
`damping_nm_s_rad` (explicit D overrides the ratio), `max_effort_nm` (None = board cap). All impedance variants
sample the trajectory exactly like the JTC (time-driven, replannable).

`joint_command_sequence_controller` is robot_msgs' `JointCommandSequenceController`, built as `Class(sequence)`.

## 3. The bench (lane bench)

### Plant: `planar_arm` (MuJoCo 3.11.0, MJCF built in code, no external assets)

- Two revolute joints `shoulder`, `elbow` about world **y**; the arm moves in the x–z plane. Base at (0, 0, 0.50).
  q = 0 points the link along +x; positive rotates toward −z (down) is NOT assumed — document the sign you choose
  and give `fk(q) -> (x, z)` and `ik(x, z) -> q` (elbow-up, analytic) helpers.
- Links L1 = 0.30 m, L2 = 0.25 m, uniform rods m1 = 1.2 kg, m2 = 0.8 kg; tool sphere r = 0.015 m, 0.3 kg at the tip.
- Gearbox: armature 0.020 / 0.010 kg·m², frictionloss 0.30 / 0.20 N·m, damping 0.05 N·m·s/rad.
- Belt (scene.belt): a box whose top is at z = 0.15 m, sliding along x at `belt_speed_m_s` (a slide joint driven by
  a stiff velocity actuator, or `geom/surfacevel`), friction 0.6. Contact force on the tool is read every physics
  step (normal = +z). The belt contact is calibrated to `contact_stiffness_n_m` / `contact_damping_n_s_m`
  (MuJoCo's negative solref is acceleration units: calibrate, and test the calibration).
- Pushes: `xfrc_applied` on the tool body.
- Physics and board rate 4 kHz (dt 0.25 ms). `nominal_dynamics(q, qd, qdd) -> tau` (mj_inverse on the nominal
  model, no payload) so input scripts can fill trajectory `effort` (gravity + inertia feed-forward).
- Plant joint names `("shoulder", "elbow")`; home q puts the tool at (0.30, 0.25).

### Servo board model (`board.py`, numpy, per joint) — moteus position mode

- Configured gains `kp_nm_rad` (300, 200), `kd_nm_s_rad` (7.5, 4.0), torque cap (12, 8) N·m, at 4 kHz.
- τ = clip(kp·(p − q) + kd·(v − qd) + ff, ±min(cap, max_effort)); `stiffness`/`damping` None → configured gains,
  else the absolute values sent; `position` NaN → no position term.
- Encoder: 0.5 ms measurement delay, velocity from a 200 Hz first-order filter; quantisation 2π/2¹⁴.
- Watchdog 0.25 s: no command latched for that long → mode 11, τ = −kd_brake·qd (kd_brake = configured kd) until the
  next command. Each entry into mode 11 is a `watchdog` event.
- Cross-check: if `bam_pid_tunning` is importable, a test compares one joint's response with its `controller_tick`
  (independent oracle); otherwise that test skips with the reason.

### Host loop (`loop.py`)

`run_episode(spec, rung, *, seed=0, plant_factory=None) -> EpisodeLog`

1. Reset the plant with `rung.scene`; start q = scene.start_q or home. Build the input script; the controller is
   `spec.build(first_message)`.
2. Host wakes at k·period (+ seeded jitter, clipped ±period/2; no wake inside a stall window).
3. On wake: `state = plant.read()` — the newest board sample that has arrived (sampled ≤ now − reply_delay), as a
   `ServoState` (stamp = sample time, seq increments per board reply at the host rate). Pass `state.joint_state()`.
4. Time `controller.tick(state, dt)` with `time.perf_counter_ns` (dt = this wake − previous wake). Script events at
   or before now are delivered before the tick (`replace_input`; a refusal is a `refused` event).
5. Stamp and send: `header.stamp` = sent_t = wake (+ compute if `include_compute`), `state_stamp`, `state_seq`.
   The board latches it at sent_t + command_delay.
6. Record one host-tick row; the plant records every physics step.
7. Reference: the active script message sampled at (sent_t − its start time), extrapolate = hold the end; that is
   the intended schedule, so a slipping controller shows tracking error.
8. Stop at `rung.duration_s`. Set `OMP_NUM_THREADS=1` before timing.

### The rung ladder (`rungs.py`) — the ruler, frozen with the gates below

All JointTrajectory rungs build trajectories with `effort` = `nominal_dynamics` (feed-forward), sampled at 4 ms.
Timing gates on every rung except the stall rungs: `missed_cycles == 0`, `latency_p99_ms <= 1000/rate_hz`.

| order | id | title | what | gates (besides timing) | objective |
|---|---|---|---|---|---|
| 1 | `R1.FreeSpace` | Free-space motion | three min-jerk moves between tool points (0.30,0.25)→(0.42,0.20)→(0.25,0.32)→(0.30,0.25), 0.8 s each, 0.3 s rests | `tracking_p95_deg <= 1.0`, `saturation_share <= 2`, `diverged == 0`, `faults == 0` | `tracking_p95_deg` ↓ |
| 2 | `R2.FastFreeSpace` | Fast free-space motion | the same path, 0.3 s per move | `tracking_p95_deg <= 3.0`, `saturation_share <= 5`, `diverged == 0` | `tracking_p95_deg` ↓ |
| 3 | `R3.BeltImpact@0.05m/s` | Belt impact at 0.05 m/s | from 40 mm above the belt at x = 0.30, straight down, constant `touch_speed` for the last 20 mm, aiming 10 mm below the surface; dwell 0.8 s on the belt moving 0.25 m/s; lift 40 mm | `contact_peak_n <= 60`, `dwell_bounces == 0`, `dwell_force_error_n <= 10` (target press force 10 N), `dwell_contact_fraction >= 95`, `diverged == 0` | `contact_max_n` ↓ |
| 4 | `R3.BeltImpact@0.10m/s` | Belt impact at 0.10 m/s | same, 0.10 m/s | same | `contact_max_n` ↓ |
| 5 | `R3.BeltImpact@0.20m/s` | Belt impact at 0.20 m/s | same, 0.20 m/s | same | `contact_max_n` ↓ |
| 6 | `R4.SidewaysPush` | Sideways push | hold at home; push +15 N along x for 0.4 s at t = 0.5 s | `push_recovery_s <= 0.5`, `push_overshoot_mm <= 5`, `diverged == 0` | `push_recovery_s` ↓ |
| 7 | `R5.RapidReplan` | Rapid replanning | a new trajectory every 0.15 s, 8 times, each from the previous one's state at that instant (position and velocity) to a seeded target within ±20° of home, 0.6 s, ending at rest | `replans_accepted >= 8`, `command_jump_max_deg <= 2`, `replan_settle_s <= 0.5`, `diverged == 0` | `tracking_p95_deg` ↓ |
| 8 | `R6.HostStall` | Host stall | R1's path with jitter 0.3 ms and one 0.5 s stall at t = 0.8 s (the F09 hang); the board watchdog brakes | `diverged == 0`, `schedule_slip_ms <= 20`, `settle_time_s <= 1.0` | `tracking_p95_deg` ↓ |
| 9 | `R7.BeltImpact@0.10m/s·host50Hz` | Belt impact, host at 50 Hz | rung 4 with the host at 50 Hz | rung 4's gates, timing gates at 50 Hz | `contact_max_n` ↓ |
| 10 | `R7.BeltImpact@0.10m/s·host500Hz` | Belt impact, host at 500 Hz | rung 4 with the host at 500 Hz | rung 4's gates, timing gates at 500 Hz | `contact_max_n` ↓ |

JointCommandSequence rungs (same plant):

| order | id | title | what | gates | objective |
|---|---|---|---|---|---|
| 1 | `S1.MoveTo` | Move to a pose | `to` both joints (speed 1.5 rad/s, max effort = cap) until `Reached` (1°), then hold 0.5 s | `steps_done >= steps_total`, `reached_error_deg <= 1.0`, `faults == 0` | `sequence_time_s` ↓ |
| 2 | `S2.SeekHardStop` | Seek a hard stop | `move_by` the elbow toward its joint limit (a hard stop in the MJCF) at 0.5 rad/s, max effort 3 N·m, until `Stall`; define that position | `steps_done >= steps_total`, `faults == 0` | `sequence_time_s` ↓ |
| 3 | `S3.HostStall` | Host stall mid-move | S1 with a 0.5 s stall at t = 0.3 s | `steps_done >= steps_total`, `diverged == 0` | `sequence_time_s` ↓ |

`rungs.ladder(box) -> tuple[Rung, ...]`, ordered. Gate numbers above are the ruler: never move them after seeing
results; a controller that fails is a finding.

## 4. Metrics (lane metrics)

`episode_metrics(log: EpisodeLog, rung: Rung) -> dict[str, float | int | None]` returns **every** name in
`metrics.names.METRICS` (None = not measured, e.g. contact on a free-space rung, timing jitter is still measured
from sent times). Formulas are the descriptions in `names.py`; definitions that need more:

- tracking error = ref_position − measured position at the host tick's sent time, interpolated from the plant
  samples (not the delayed state); `robot_msgs.compare` for ErrorStats where it fits. Worst joint, degrees.
- tool error = |fk(ref) − tool_pos| (ref_tool_pos is in the log).
- contact: first touch = first sample with in_contact; transient window [touch, touch + 30 ms]; dwell = the rung's
  dwell window from `log.meta["dwell"] = (t0, t1)`; a bounce = an in_contact → not-in-contact transition inside
  the dwell, debounced 2 ms; target press force from `log.meta["press_target_n"]`.
- push window from `log.meta["push"] = (t0, t1, axis)`; recovery = first time after t1 that |tool − pre-push
  tool| stays < 1 mm for 50 ms.
- timing: from sent_t and state_stamp only (black box). nominal period = `log.nominal_period_s`.
- cost: compute from compute_s; `command_fields` = mean count of non-NaN fields among position, velocity,
  feedforward, stiffness, damping, max_effort per joint; `wire_bytes_per_tick` = joints × (2 + 4 × fields)
  (one register header + float32 values, moteus position-mode frame).
- sequence: from `log.events` (`step_done` events with outcome) and `log.meta["steps_total"]`.

`evaluate(rung, metrics) -> list[GateResult]` (uses `bench.types.judge`); `run_result(log, rung) -> RunResult`.

`summarize(box, rungs, results) -> dict` (results-1 `summary`): per controller `gates_passed`, `gates_total`,
`rungs_passed`, `rungs_total`, `objective` per rung and its rank among the box, `compute_us_p99` (median over
rungs); `pareto` = per belt rung, the non-dominated set on (R1 `tracking_p95_deg`, that rung's `contact_max_n`,
`compute_us_p99`); `recommendation` = the controller with the most rungs passed, then most gates passed, then the
lowest `compute_us_p99`, with a one-line `why` naming those numbers; per-rung `best` = lowest (or highest)
objective among controllers that passed that rung's gates (None if nobody did).

## 5. Results JSON (`results/<box-slug>/results.json`, schema `robot-controllers/results-1`)

```json
{
  "schema": "robot-controllers/results-1",
  "box": {"slug": "...", "name": "JointTrajectory → ServoCommand", "input": "JointTrajectory",
          "output": "ServoCommand", "wandb_project": "Controller · JointTrajectory to ServoCommand"},
  "generated": {"commit": "...", "dirty": false, "robot_msgs": "0.2.0 @ sha", "plant": "planar_arm",
                "host": "hostname", "python": "3.12.3", "mujoco": "3.11.0", "date": "2026-11-12"},
  "rungs": [{"id": "...", "title": "...", "family": "...", "order": 1, "description": "...", "duration_s": 3.0,
             "params": {}, "timing": {"rate_hz": 100, ...}, "scene": {...},
             "gates": [{"metric": "...", "op": "<=", "value": 1.0, "why": "..."}],
             "objective": "tracking_p95_deg", "minimize": true}],
  "controllers": [{"name": "...", "title": "...", "runs_on": "board", "config": {...}, "variant_of": null}],
  "results": [RunResult.to_dict(), ...],
  "summary": {"per_controller": {...}, "per_rung": {...}, "pareto": {...}, "recommendation": {...}},
  "wandb": {"project_url": null, "reports": {}}
}
```

`RunResult.trace` keys (downsampled to 200 Hz from the plant samples unless noted): `t`; `q_deg.<joint>`;
`ref_deg.<joint>` (host ticks interpolated); `err_deg.<joint>`; `tau_nm.<joint>`; `tool_x_mm`, `tool_z_mm`;
`contact_fn_n` (**1 kHz** inside [touch − 20 ms, touch + 80 ms], 200 Hz elsewhere: the key `contact_t` carries its
own time base); `compute_us` (per host tick) with `tick_t`. Floats rounded to 4 significant digits.

The results JSON is the ledger (the record); W&B gets a copy and the site renders it.

## 6. W&B (lane wandb)

- Entity `zach-yamaoka-independent`. One project per box: `Box.wandb_project`; hub `Controllers` for cross-box
  reports. Online (sim data, no rig data leaves the machine).
- One run per (controller, rung, seed): id = `sha1("robot_controllers|box|controller|rung|seed|digest")[:16]`
  (digest = sha1 of the run's metrics JSON) so identical numbers resume, new numbers make new runs and the old
  ones get `evaluation_state = superseded` (never deleted). name `"<controller> @ <rung>"` (≤ 128 bytes),
  group = controller, job_type = `rung`, tags {rung family, "sim", "latest"}.
- config: box, input_type, output_type, controller, runs_on, controller config fields, rung, rung params, host
  timing, plant, commit, dirty, robot_msgs version, evaluation_state. summary: every metric (units in the key),
  `gate/<metric>` text ("pass 0.62 <= 1.0" / "FAIL ..." / "not measured"), `passed`, `objective`.
  History: the trace's series at their own step (so line plots show the run).
- Views and reports built in code, saved in place via a committed registry JSON (`tracking/wandb_views.json`):
  per box a Scoreboard (controller × rung pass table), Performance vs cost (scatter tracking vs compute,
  contact vs compute), Contact (peak and dwell force on belt rungs), Timing; per rung a saved view.
  Rewrite forge.coreweave.com URLs to wandb.ai. Weave leaderboard per box via bam_trackio's `bbo.py` loaded by
  file (never import bam_trackio), optional (`--weave`).
- Pure record building (`records(results) -> list[dict]`) is testable without wandb; wandb is imported only inside
  functions that talk to W&B. Logging refuses a dirty tree unless `--allow-dirty`.

## 7. Site (lane site)

Copy and adapt `/home/bam/robot_msgs/website` (chrome byte-identical where possible: site.css, site.js,
highlight.py, serve.py, generic tests). Generated from `robot_controllers.registry` + `metrics.names` +
`results/*/results.json`; nothing written per controller. Port **4494**. Pages:

- `/` landing: what a controller is here (black box: input message → ServoCommand), the boxes with their
  controllers, the recommendation per box, install + a 10-line same-thread example.
- `/boxes/<slug>/`: the box: input/output chips linking to robotmsgs.com type pages, the rung ladder with gates,
  the leaderboard (controller × rung: objective value, pass/fail, best highlighted), Pareto plots, the
  recommendation and why, the W&B project link.
- `/controllers/<slug>/<name>/`: summary, I/O chips, where it runs (an inline SVG of host ↔ bus ↔ board showing
  where K and D live), parameters table (config fields, defaults, units), an example (same-thread loop), per-rung
  results table with gate verdicts, per-rung plots (tracking traces in degrees, contact force trace), cost
  (compute µs p50/p99, fields, bytes), self-report keys, prior art, W&B run links. Planned controllers get a page
  saying not built, with prior art.
- `/rungs/` the ladder for every box, `/metrics/` the catalogue.
- Sidebar: search, Overview (Home, Rungs, Metrics), then one group per box headed `Input → Output`, listing its
  controllers (planned ones marked).
- Angles in degrees everywhere a human reads them.

## Amendment 1 (2026-11-12, after the build lanes; a barrier, applied alone)

1. **Compute cost is thread CPU time**, not wall time (`EpisodeLog.compute_s`, `compute_us_*`, and the simulated send
   delay when `include_compute`). The shared machine ran at load ~100; wall time counted other processes' turns as
   100+ ms ticks and failed timing gates at random. Wall time stays in `meta["compute_wall_s"]`.
2. **`Gate.applies = "if_measured"`**: a metric that does not exist for a controller by design passes as "n/a"
   instead of failing as "not measured". Used once: R5's `command_jump_max_deg` (host-torque impedance never
   commands a position). Every other gate keeps "coverage counts".
3. **Index-driven controllers are configured for the rung's host rate**: the loop sets `control_period_s` when the
   config has it (the tape feeder), as a deployment would.
4. Sequence `steps_done >= steps_total` gates are the literal step count of each rung's sequence; S1 and S2 carry
   the timing gates, S3 (the stall rung) does not.
5. Belt friction is the plant's own Coulomb law (μ 0.6 on the previous step's normal force, smoothed below 0.02 m/s
   slip): MuJoCo's soft friction chattered a lightly pressed tool off the sliding belt.
6. The first tick after build or `replace_input` samples t = 0; the tape feeder accepts a new input once `done`.


## Amendment 2 (2026-11-15: several source implementations of one black box; a barrier, applied alone)

Zach, 2026-11-15: *"a controller template with several source implementations of the same black box: Python today
(robot_controllers), now C++"*.

1. **`ControllerSpec.implementation`** ∈ `python` | `cpp` (default `python`). A second implementation of a law is its
   own spec, named `<reference>_<language>`, with `variant_of` = the reference spec and the reference's `runs_on` and
   `config_target`; it is built the same way (`Class(message, config)`), gets its own rows in the results JSON and its
   own W&B runs, and every test parametrized over the box's built controllers runs on it.
2. **Parity is its acceptance.** On randomized trajectories, late and irregular dt, the hold at the end,
   `replace_input` mid-run and in every status, and the path-tolerance abort, every tick's ServoCommand equals the
   reference's to 1e-12 and the status and diagnostics match (`tests/test_cpp_parity.py`; bit-exact today:
   `PARITY_TOLERANCE=0` passes). On the ladder every metric equals the reference's except compute.
3. **`joint_trajectory_controller_cpp`**: the law is `controllers/cpp/include/robot_controllers/joint_trajectory_controller.hpp`
   (C++17, header-only; no allocation, lock or I/O in `tick`; at most 64 joints; built with `-ffp-contract=off` so
   `(1 - w)·a + w·b` rounds as numpy does). The Python class loads `controllers/cpp/jtc_capi.cpp`'s C ABI with ctypes
   (stdlib): no new dependency, `pyproject.toml` untouched. It compiles the shim on first use into the cache
   (`$ROBOT_CONTROLLERS_CACHE`, else `~/.cache/robot_controllers`; needs a C++17 compiler); `ROBOT_CONTROLLERS_JTC_LIB`
   points at a library built elsewhere. `diagnostics()` adds `implementation` and `law_cpu_ns` (the law's thread CPU
   time inside C++, without the ctypes and ServoCommand cost that `compute_s` includes).
4. C++ users take the header through `controllers/cpp/CMakeLists.txt` (`robot_controllers::headers`). The bam_ws
   moteus controller node runs this header in its real-time thread, so the law ranked here is the law on the arm.
   **Erratum (2026-11-20):** the node has run only on the twin; on a real bus it is hold-only (its README: "Nothing here
   has touched the arm"). The real arm's pick cycle streams its own sampler (bam_ws `repick.PanDriver` + `PlanClock`), and
   the real-arm JTC is arm_motion_bench's lane J (`fullarm_jtc.py`, in progress). The sentence above is the goal, not yet a fact.
5. One deliberate difference: a state missing one of the trajectory's joints raises the same KeyError, but before the
   clock advances (the Python law advances first).


## Amendment 3 (2026-11-20: feed-forward and feedback as pure functions, and where and how often each runs; a barrier, applied alone)

Zach, 2026-11-20 (Daily Note, `# Controllers`): *"The feedforward models it should accept as pure functions. the feedback
model as well. Success to me looks like: Given a feed forward model, Given a feedback model. what is the best way you
basically lay these things out...? computation cost, time, etc."* · *"how and where you do the feedforward control or the
feedback control ... when and where and how often do we do thoose computations?"* · *"Surely thats just one that like just
fowrwards the joint trajectory its given, and feedback runs on the driver. that is just alike a first step"*.

A controller in the JointTrajectory box is now three choices on top of one trajectory: a **feed-forward model**, a
**feedback model** and a **layout** (where each one is evaluated and how often). The built controllers are points in that
space; the composed controller below reaches all of them and the ones between, so the question "given this FF and this FB,
which layout?" is a sweep, not a new controller per answer.

### 3.1 The pure-function types (`src/robot_controllers/models.py`, contract)

- **`FeedforwardModel`**: `ff(q, qd, qdd) -> tau`. numpy float arrays in the trajectory's joint order, SI (rad, rad/s,
  rad/s², N·m), the torque PHYSICAL at the output shaft, never a board's torque (amendment 2026-12-11: Zach, "yes that
  needs to be updated"). One joint's model in robot_models' parameters is `JointFeedforward(inertia_kg_m2, gravity_nm,
  gravity_bottom_rad, coulomb_friction, viscous_friction, coulomb_band_rad_s)` (`from_servo_joint(ServoJoint)`); a
  bound robot_models servo rung fills the slot directly with `servo_feedforward(rung, gravity_nm=,
  gravity_bottom_rad=, load_inertia_kg_m2=)` (its inertia + the load's, gravity, and the rung's own `predict(q̇)`).
  The board's kt belief lives at the driver edge, explicit: `to_board_torque(command, kt_scale)` divides the
  command's `feedforward_effort` by `kt_scale` (physical N·m per board N·m); stiffness, damping and max_effort pass
  unchanged (`BOARD_NATIVE_FIELDS`: every gain and cap here is still a board-configured number). Shape `(n,)` → `(n,)`, and `(N, n)` → `(N, n)` (plan-time evaluation calls it once on every sample).
  **Pure:** no state, no clock, no I/O, no randomness; equal inputs give equal outputs and the inputs are never written.
- **`FeedbackModel`**: `fb(q_ref, qd_ref, q, qd) -> tau`, the same conventions. Pure as above (no integrator state: an
  integral is a later amendment with its own `integral_share_pct`). A feedback a servo board can close also has
  **`gains(q_ref) -> (kp, kd)`** (N·m/rad, N·m·s/rad per joint) and is exactly `kp·(q_ref − q) + kd·(qd_ref − qd)` with
  those gains: that is what lets the layout move it onto the board. A feedback without `gains` can only run on the host.
- Built models (`models.py`):
  - `PD(kp_nm_rad, kd_nm_s_rad)`: constant gains; `gains` returns them.
  - `InertiaScaledPD(bandwidth_hz, damping_ratio, mass_matrix)`: computed-torque feedback,
    `tau = M(q)·(ωn²·e + 2ζωn·ė)` with ωn = 2π·bandwidth, `mass_matrix(q) -> (n, n)` a pure function. On the host it uses
    the full M(q) at the measured q; `gains(q_ref)` returns `diag(M(q_ref))·ωn²` and `diag(M(q_ref))·2ζωn` (the diagonal
    part a board can render; the coupling is dropped there, which is the layout's measured cost).
  - `ZERO_FEEDFORWARD`: `tau = 0`.
- Planar-arm models (`bench/arm_models.py`, the bench's own robot; numpy only, no MuJoCo):
  `planar_arm_feedforward(terms, arm=ARM, payload_kg=0.0)` with `terms` ⊆ {`gravity`, `inertia`, `coriolis`, `viscous`,
  `coulomb`} (`coulomb` = frictionloss·tanh(qd / 0.01 rad/s)), and `planar_arm_mass_matrix(arm=ARM)`. Closed-form
  two-link rigid-body dynamics with the armature. **Oracle:** with terms {gravity, inertia, coriolis, viscous} it equals
  `arm.nominal_dynamics` (MuJoCo `mj_inverse`) to 1e-9 N·m on random (q, qd, qdd); M(q) equals `mj_fullM`.

### 3.2 The layout (`src/robot_controllers/models.py`)

`Layout(feedforward_at, feedback_at, lookahead_s=0.0)`, frozen:

| field | value | means | evaluated |
|---|---|---|---|
| `feedforward_at` | `trajectory` | use the trajectory's own `effort` column as given (0 when absent): today's JTC | never |
| | `none` | feed-forward 0 | never |
| | `plan` | `ff` on every trajectory sample once, at build and at `replace_input`; the tick only samples the column | plan time |
| | `host_reference` | `ff(q_ref, qd_ref, qdd_ref)` at the sampled reference, every tick | host rate |
| | `host_measured` | `ff(q, qd, qdd_ref)`: position and velocity terms at the measured state, acceleration from the reference | host rate |
| `feedback_at` | `board` | position = q_ref, velocity = qd_ref; stiffness/damping = `fb.gains(q_ref)` sampled at build time from the first sample (constant gains); `fb = None` sends None = the board's configured gains | board rate |
| | `board_scheduled` | as `board`, but `fb.gains(q_ref)` every tick, sent as stiffness/damping | host rate (gains), board rate (law) |
| | `host` | position NaN, velocity None, stiffness 0, damping 0; feed-forward += `fb(q_ref, qd_ref, q, qd)` from the measured state (as `joint_impedance_host`) | host rate |
| | `split` | host spring + board damper: position NaN, velocity = qd_ref, stiffness 0, damping = kd of `fb.gains(q_ref)` at build; feed-forward += kp·(q_ref − q) (as `joint_impedance_host_spring`) | host (K), board (D) |
| `lookahead_s` | ≥ 0 | the reference is sampled at clock + lookahead (the bus delay a board-side law lags by; 2026-11-12 finding) | |

Invalid pairs raise `ValueError` at build: `board`, `board_scheduled` or `split` with a feedback without `gains`;
`host`, `board_scheduled` or `split` with `fb = None`; `plan` / `host_*` with `ff = None`.

### 3.3 The composed controller (`src/robot_controllers/controllers/layout.py`)

`LayoutController(trajectory, LayoutConfig(feedforward=None, feedback=None, layout=Layout("trajectory", "board"),
max_effort_nm=None, path_tolerance_rad=None))`. Time-driven exactly as the JTC (`TrajectoryClock`, `TrajectorySampler`,
the hold at rest after the end, `status`, the path-tolerance abort and hold, `replace_input` with t = 0 at the next
tick). Velocity/acceleration of the reference: the sampler's velocity; the acceleration is the trajectory's own
`accelerations` when it has them, else the finite difference of its velocities on its own grid (`np.gradient`), sampled
linearly like the rest and held at the ends. `plan` evaluates `ff` on the trajectory's samples and the tick interpolates
that column linearly, so it equals `host_reference` exactly on the sample grid and differs between samples by the
interpolation error (part of what the sweep measures).

Self-report (`diagnostics()`, plus `last_split() -> (tau_ff, tau_fb_host)` arrays of the last tick): `layout`,
`feedforward_at`, `feedback_at`, `plan_compute_s` (thread CPU time spent evaluating `ff` at plan time, summed over every
`plan` load). **Acceptance = parity with the built controllers, every tick's ServoCommand equal to 1e-12:**
- `LayoutConfig()` (trajectory FF, board, no fb) ≡ `joint_trajectory_controller`.
- trajectory FF + `PD(K, D)` at `board` ≡ `joint_impedance_board` with explicit K and D; at `host` ≡ `joint_impedance_host`;
  at `split` ≡ `joint_impedance_host_spring`.
- `plan` ≡ `host_reference` in every command when every tick lands on a trajectory sample (to 1e-9, the clock's float
  sum), at different cost.

### 3.4 Metrics added (`metrics/names.py`; new family `decomposition`)

The commanded torque is split three ways at the board, every physics step: `tau_ff` (the feed-forward field latched on
the board), `tau_fb_board` (the board's PD term, `kp(p − q) + kd(v − qd)`), and the host's feedback, which rides inside
the feed-forward field and is taken from the controller's `last_split()` (the only self-report a metric uses; a
controller without `last_split` has `tau_fb_host` = 0). On a real moteus `tau_fb_board` = measured torque − the sent
feed-forward, so the same names hold on the rack.

| name | unit | family | better | definition |
|---|---|---|---|---|
| `fb_share_pct` | % | decomposition | lower | 100 · RMS(tau_fb_board + tau_fb_host) / RMS(tau_applied), worst joint. Zach 2026-11-11: "low feedback torque, where most of it is coming from feedforward terms" |
| `fb_rms_nm` | N·m | decomposition | lower | RMS(tau_fb_board + tau_fb_host), worst joint: what the feed-forward model left for feedback to close |
| `ff_rms_nm` | N·m | decomposition | none | RMS of the feed-forward the feed-forward model carried (context) |
| `plan_compute_ms_per_s` | ms/s | cost | lower | plan-time CPU (`plan_compute_s`) per second of trajectory, ms |
| `host_duty_pct` | % | cost | lower | compute_us_p50 × host rate / 10⁴: share of one core the tick uses |
| `wire_bytes_per_s` | bytes/s | cost | lower | wire_bytes_per_tick × host rate |
| `torque_rate_rms_nm_s` | N·m/s | health | lower | RMS of d(tau_applied)/dt over the board samples, worst joint (chatter, a host-rate law's steps) |

### 3.5 Rungs added (JointTrajectory box; the existing ten unchanged)

| order | id | what | gates | objective |
|---|---|---|---|---|
| 11 | `R8.FastFreeSpace·payload` | R2's path with a 0.3 kg payload on the tool that no feed-forward model knows (model error) | R2's | `tracking_p95_deg` ↓ |
| 12 | `R9.FastFreeSpace·host50Hz` | R2 with the host at 50 Hz | R2's, timing gates at 50 Hz | `tracking_p95_deg` ↓ |
| 13 | `R9.FastFreeSpace·host500Hz` | R2 with the host at 500 Hz | R2's, timing gates at 500 Hz | `tracking_p95_deg` ↓ |

Their gates are R2's numbers, frozen with this amendment, never moved after results. A cost metric's rate is the rung's
host rate.

### 3.6 The layout sweep (`bench/layouts.py`, CLI `robot-controllers layouts`)

The answer to "given FF and FB, which layout?" as a ledger: `results/layouts/results.json`, schema results-1, box
JointTrajectory. Controllers are `LayoutController` configs named `ff=<model>@<at>+fb=<model>@<at>`:
- feed-forward models: `trajectory` (only with `feedforward_at="trajectory"`: the rung's own effort column), `none`
  (only with `feedforward_at="none"`), `gravity`, `rigid_body` (gravity + inertia + coriolis + viscous = the nominal model),
  `rigid_body_coulomb` (+ coulomb);
- feedback models: `board_gains` (`fb = None`: the board's configured kp/kd, the simple JTC), `pd` (`PD` = the board's
  configured kp/kd as a pure function, so it can move to the host or split), `ctc` (`InertiaScaledPD` on
  `planar_arm_mass_matrix`, ζ 0.9, its bandwidth chosen so that its shoulder kp at home equals the board's configured
  shoulder kp, 300 N·m/rad: CTC and PD compared at equal stiffness where the arm starts; the number is recorded);
- every valid (FF placement × FB placement) pair;
- rungs R1, R2, R4, R6, R8 and both R9 (free space, fast at 100 Hz, push, host stall, model error, fast at 50 and
  500 Hz): the host rate is a rung's, as R7 does it, so every number in the sweep is on a frozen rung.

API (the acceptance test calls these): `layout_spec(ff_model, ff_at, fb_model, fb_at) -> ControllerSpec` (built,
`target` = `LayoutController`, its `default_config` carrying the functions and the `Layout`; name as above; `runs_on`
= `board` for board / board_scheduled, `host` for host, `split` for split), and `recommend(candidates) -> dict`, where
each candidate is a mapping with `name`, `passed` (every gate on every swept rung), `tracking_p95_deg` (R2),
`host_duty_pct`, `plan_compute_ms_per_s`, `wire_bytes_per_s`; it returns `{"name": <str | None>, "why": <str>}`.

Summary per (FF model, FB model) → **recommended layout = the cheapest layout (lowest host_duty_pct, then
plan_compute_ms_per_s, then wire_bytes_per_s) among those that pass every gate on every swept rung and whose R2
`tracking_p95_deg` is within 10 % of the best passing layout's**, with a one-line `why` naming the numbers. If none
passes, that is the finding and the summary says so. Every placement except `trajectory` ignores the trajectory's own
`effort` column (the rungs fill it with the nominal model), so the feed-forward is only ever the named model.

### 3.7 Write set

The amendment's builder writes `models.py`, `controllers/layout.py`, `bench/arm_models.py`, `bench/layouts.py`, the
board/loop/log changes for the torque split, `metrics/names.py` + the metric modules, `rungs.py` (two rungs), `registry.py`
(the catalog entries), `bench/cli.py`, `results/layouts/`, and tests. **`tests/test_layout_acceptance.py` is the
dispatcher's, written before the build and read-only to the builder.**

### 3.8 Addendum after the first sweep (2026-11-20, dispatcher; a barrier, applied alone)

Two changes the first sweep (`22c2ffb`) showed were needed. Neither moves a gate.

1. **`fb_share_pct` is the arm's share, in traj_compare's formula.** It was the worst joint's RMS ratio. On R1 that
   picked the elbow, which carries ~0.6 N·m RMS at home, of which ~0.45 N·m is the board's kd times the encoder's
   quantisation buzz (`board.py` models it on purpose; no feed-forward can remove it), and the ratio passed 100 % when
   feedback opposed the feed-forward (154 % for pd@host). Now
   `fb_share_pct = 100 · Σ_joints Σ_samples |fb| / (Σ|ff| + Σ|fb|)`, where ff is what the feed-forward model carried and
   fb is the board's PD term plus the host's feedback. That is traj_compare's per-joint `fb_share`
   (`traj_compare/analysis.py`), summed over the joints, so a run shows the same number in both tools and an idle joint
   can't dominate. New diagnostic **`fb_share_lf_pct`** (%, decomposition, lower): the same after a first-order 50 Hz
   low-pass of ff and fb. That is what a better model could still take off the feedback; the buzz is a floor beneath it.
   `fb_rms_nm` and `ff_rms_nm` stay worst-joint, unfiltered. The acceptance test is unchanged and must pass on this
   definition (dispatcher's check: R1 no feed-forward 99.9 % vs `rigid_body@plan` 14.3 %).
2. **Lookahead is a swept dimension.** The first sweep left `lookahead_s` at 0, so every board-side law tracked a
   reference that reached the board 5.5 ms late (the 2026-11-12 finding). Dispatcher's check on R2:
   `trajectory + board_gains@board` 1.68° → 0.35° with `lookahead_s = 0.0055` (the rung's `command_delay_s`),
   `rigid_body@plan + ctc@board_scheduled` 2.01° → 0.53°, `rigid_body@plan + pd@split` 1.05° → 2.35° (worse: its host
   spring already acts on a stale measurement). `layout_spec(ff_model, ff_at, fb_model, fb_at, lookahead_s=0.0)`; a
   non-zero lookahead adds `+la=<ms>ms` to the name (`ff=trajectory@trajectory+fb=board_gains@board+la=5.5ms`), and
   the name check accepts it. The sweep runs every valid layout at `lookahead_s` ∈ {0, 0.0055}.
3. **Cost in `recommend` is less noisy.** `host_duty_pct` varied 2–4× between identical laws on the shared host. The
   candidates' `host_duty_pct` is now the median over the swept rungs of `compute_us_p50`, expressed at 100 Hz
   (median µs × 100 / 10⁴), so one noisy rung can't flip a pick. Everything else in the rule stays.
4. `joint_impedance_host` and `joint_impedance_host_spring` get `last_split()`, so their host feedback counts as
   feedback on the main ladder.

## Amendment 4 (2026-11-20: host rate, speed, lookahead calibration, a moving target, and a UR5e; a barrier, applied alone)

Zach, 2026-11-20: "why is 50hz a meaning control hz? I would be curious to see more clearly how the results change with
different control frequency … Can you please run examples on the UR robot arm. and also try trajectories at different
speeds. I kinda want to make this a nice stable conclusion." And: "how that can be calibrated on how far the look ahead
should be? how that that impact when you are doing like syncing to catch a moving item where timing is very important?
… how reliabiliy does look ahead work?"

What the dispatcher measured before writing this (scratch runs on `a07fef1`, R2's path, `trajectory@trajectory +
board_gains@board`):

- **Rate.** With `lookahead_s` = 5.5 ms, R2 tracking p95 is 13.7° at 10 Hz, 2.05° at 25 Hz, 0.775° at 50 Hz, 0.347° at
  100 Hz, 0.152° at 200 Hz and 0.098° at 500 Hz. The board closes feedback at 4 kHz whatever the host does, but between
  two commands it walks the setpoint at the sent (tangent) velocity and holds the feed-forward. The error from that grows
  with the square of the period.
- **Interpolation.** If the host sends the *secant* velocity `(p(t+T) − p(t))/T` instead, the walk lands on the next
  sample. The trajectory is known ahead, so this costs nothing. R2 p95 then drops to 0.223° at 50 Hz and 0.979° at
  10 Hz. Adding the effort sampled at the middle of the hold (`t + T/2`) gives 0.201° at 50 Hz and 0.122° at 100 Hz.
  It is flat above 100 Hz (0.116° at 200 Hz, 0.115° at 500 Hz).
- **Lookahead calibration.** The tracking error is V-shaped in the lookahead: lowest at 5.0–5.5 ms, rising about 0.3°
  per ms either side on R2 at 100 Hz. One run at lookahead 0 gives the delay directly: the shift τ that minimises
  `Σ_j RMS(ref_j(t − τ) − q_j(t))` is 5.50 ms, the bus delay.
- **Real bus.** The rig's 50 Hz comes from the bus, not the host. One fdcanusb exchanges with all seven boards in
  ~15.5 ms (p95 16.4 ms, 2026-11-18), so a 10 ms tick cannot hold it (bam_ws PEP 0048, `full_arm.py:77-80`). The
  twin's 5.5 ms down-delay is a model fit (`rack_truths.py:240-250`), not a timed number. On one bus the boards are
  served in turn, so each joint's delay differs. Per-joint delay and lookahead are therefore part of this amendment.

### 4.1 The layout gains interpolation and per-joint lookahead (`models.py`, `controllers/layout.py`)

- `Layout.interpolation` ∈ {`tangent` (default, today's behaviour), `secant`, `secant_mid_ff`}. Let s be the sample time
  (clock + the joint's lookahead) and T the controller's nominal host period. T is `LayoutConfig.control_period_s`,
  which the bench sets from the rung's rate through `_rate_overrides`, as for the tape controllers.
  - **`secant`:** the velocity sent is `(p(s + T) − p(s)) / T`, with p sampled by `TrajectorySampler`. It holds the
    last sample past the end, so the final secant walks onto the end point. The at-rest rule stays: velocity 0 once
    s ≥ end.
  - **`secant_mid_ff`:** additionally, everything the feed-forward reads from the reference is taken at `s + T/2`. That
    covers the effort column for `trajectory`, the plan-time column for `plan`, and the reference sample for
    `host_reference`. `host_measured` still uses the measured q, qd, with the reference qdd at `s + T/2`.
  - **Host and split feedback** are evaluated at the tick as today. Split's board damper gets the secant velocity
    as its target.
  - A non-default interpolation adds `+interp=<value>` to the name (after `+la=…`).
- `Layout.lookahead_s` may be a tuple, one value ≥ 0 per joint in the trajectory's joint order; a scalar applies to all
  joints. Each joint's reference (position, velocity, the feed-forward's sample) is taken at clock + its own lookahead.
  Feedback models that need the whole vector (`InertiaScaledPD`) take each joint's own sample. Name:
  `+la=<ms>/<ms>/…ms`, each `:g`. `Layout.check` refuses a tuple of the wrong length at build.
- `layout_spec(ff_model, ff_at, fb_model, fb_at, lookahead_s=0.0, interpolation="tangent", arm="planar_arm")`; the
  name check in `core.py` accepts the new suffixes.
- The defaults reproduce today's commands bit for bit. `test_layout_acceptance.py` must keep passing unchanged.

### 4.2 The bus gains per-joint delay and jitter (`bench/types.py`, `bench/plant.py`)

- `HostTiming.command_delay_s` may be a tuple, one value per plant joint: joint j's part of a command latches at
  sent + delay_j.
- `HostTiming.command_delay_jitter_s` (default 0): each command's delay gets one draw u ~ U(−jitter, +jitter). It comes
  from its own generator seeded from the episode seed, so the host wake-jitter draws never shift. The draw is added to
  every joint's delay. Latches stay first-in first-out per joint, as on a CAN bus: a command never latches before the
  one sent before it, and if it would, it latches on the same tick.
- With the defaults the episode is identical to today's: same samples, same latches, same metrics.

### 4.3 Lag, sync and the calibration (`metrics/lag.py`, `metrics/names.py`)

- `estimate_lag_s(log, *, per_joint=False, max_s=0.030, step_s=0.00025)` (reads only `log.t`, `log.q`, `log.sent_t`,
  `log.ref_position`): the shift τ ∈ [−max_s, +max_s] on a step_s
  grid that minimises `Σ_j Σ_i (ref_j(t_i − τ) − q_j(t_i))²`.
  - **Data:** the plant samples t_i in [first sent_t + 0.05 s, last sent_t]. `ref` is `log.ref_position`, linear in
    `log.sent_t`. A tie goes to the smallest |τ|.
  - **`per_joint=True`:** returns one τ per joint, or None for a joint whose reference moves less than 0.1° peak to peak.
  - **Sign:** positive means the arm lags the reference.
- `calibrate_lookahead(spec_at, rung, *, seed=0) -> tuple[float, ...]`. It runs `spec_at(0.0)` (a callable lookahead
  → spec) once on `rung`, returns the per-joint `estimate_lag_s` clipped at ≥ 0, and fills a None joint with the median
  of the others. This is the one-run calibration procedure, the same one a real arm's log would go through.
- New metrics:

  | name | unit | family | better | definition |
  |---|---|---|---|---|
  | `tracking_lag_ms` | ms | tracking | none | 1000 · `estimate_lag_s(log)` (whole arm, signed) |
  | `sync_error_p95_mm` | mm | tracking | lower | the sync window's 95th percentile of the tool's distance from the target point (below) |
  | `sync_timing_ms` | ms | tracking | none | 1000 · mean over the sync window of (target x − tool x) / belt speed: signed, positive = behind the item |

  The sync metrics exist only on a rung whose `params` carry `sync_start_s`, `sync_end_s` and `belt_speed_m_s`, and
  are None elsewhere. The target point at t_i is `log.ref_tool_pos` linearly interpolated in `log.sent_t`. The tool is
  `log.tool_pos`.

### 4.4 Rung variants and one new rung (`bench/rungs.py`)

The main ladders are unchanged except for one rung appended to the JointTrajectory ladder. The variants are functions,
not ladder rungs.

- `rate_variant(rung, rate_hz)`:
  - The rung with `timing.rate_hz` replaced, every other timing field kept.
  - id `<id>·host<rate:g>Hz`; gates = the rung's gates without its two timing gates, plus `timing_gates(rate_hz)`;
    `params["host_rate_hz"] = rate_hz`; everything else identical.
  - `rate_variant(R2, 50)` and `R9.FastFreeSpace·host50Hz` have equal timing, gates (as sets of
    (metric, op, value)) and scripts.
- `speed_variant(rung, move_s)`: for rungs with `params["move_s"]` (R1, R2, U1, U2):
  - The same path at `move_s` per move, `duration_s` = script duration + 0.6 s, id `<id>·move<move_s·1000:g>ms`.
  - Gates = the base rung's.
  - Params gain `move_s`, `peak_joint_speed_deg_s` and `peak_tool_speed_m_s`, computed from the script's reference.
  - `speed_variant(R2, 0.8)`'s script equals R1's; `speed_variant(R2, 0.3)`'s equals R2's.
- `bus_variant(rung, command_delay_s, jitter_s=0.0)`: timing with those fields replaced. id
  `<id>·bus<ms>ms[±<ms>ms]`, with a tuple written as `<ms>/<ms>/…`.
- `sync_variant(belt_speed_m_s)`: the rung below at another belt speed.
- **`R10.BeltSync@0.25m/s`** (order 14, family `sync`, JointTrajectory):
  - A virtual item rides the belt at 0.25 m/s along +x, 50 mm above the belt top (tool centre z = 0.20 m). The belt
    itself is off: there is no contact.
  - The tool path: hold at (0.11, 0.20) for 0.3 s; quintic blend to (0.16, 0.20), from rest to v; cruise to
    (0.36, 0.20) at v (the sync window); quintic blend to (0.40, 0.20), from v to rest; hold 0.3 s.
  - Each blend takes 2 · its distance / v. The scene's `start_q` is the elbow-up IK of the first point.
  - Params: `belt_speed_m_s`, `sync_start_s` and `sync_end_s` (the cruise window).
  - Gates: `sync_error_p95_mm` ≤ 5 ("the tool stays within 5 mm of a point riding the belt"),
    `saturation_share` ≤ 5, `diverged` == 0, and the timing gates. Objective `sync_error_p95_mm`.
  - The study's speeds: 0.10, 0.25, 0.50 and 1.00 m/s.

### 4.5 A UR5e plant (`bench/ur5e.py`, `bench/models/ur5e_bare.xml` + its LICENSE)

- **Model.** The links are the MuJoCo Menagerie UR5e's kinematics and inertials (BSD-3, ROS-Industrial). They are
  vendored from bam_ws `bam_pid_tunning/tests/fixtures/ur5e_bare.xml`: no meshes, no actuators, no contacts.
- **Truth.** Six joints `shoulder_pan_joint … wrist_3_joint`, with the values from bam_pid_tunning `arm_truths.ur5e_arm`:
  armature (0.5, 0.5, 0.5, 0.08, 0.08, 0.08) kg·m², frictionloss (4.0 ×3, 0.8 ×3) N·m, damping (2.0 ×3, 0.3 ×3)
  N·m·s/rad, 4 kHz physics.
- **Home and tool.** Home is (0, −1.2, 1.4, −1.6, −1.57, 0) rad. The tool is a site 0.1 m out along the flange (wrist_3
  body, `0 0.1 0`, Menagerie's attachment site). `Scene.payload_kg` adds a point mass there; `Scene.belt` and pushes
  are refused (ValueError).
- **Boards.** The same moteus board model with these values:
  - torque caps (150 ×3, 28 ×3) N·m (UR5e datasheet);
  - encoder 2^14 counts, and every other `BoardConfig` field at its default;
  - gains at the twin shoulder's bandwidth: `kp_j = M_jj(home) · ωn²`, `kd_j = 2 ζ ωn · M_jj(home)`. Here M is the full
    joint-space mass matrix at home, armature included. ωn = √(300 / M₁₁ᵖˡᵃⁿᵃʳ(home)) and ζ = 7.5 / (2 √(300 · M₁₁ᵖˡᵃⁿᵃʳ(home))),
    from the planar arm's shoulder (39.7 rad/s and 0.496). Unrounded.
- **Feed-forward models** (`ur5e_feedforward(terms)`, pure, as §3.1): `gravity`, `rigid_body` (+ inertia, Coriolis and
  viscous: the nominal model the U rungs fill effort with) and `rigid_body_coulomb` (+ frictionloss · tanh(qd / 0.01)).
  Each is MuJoCo `mj_inverse` on its own private copy of the nominal model (no payload).
- **Feedback models.** `ur5e_mass_matrix()` is the mass matrix by `mj_fullM`. `ctc` is `InertiaScaledPD` with ζ 0.9,
  its bandwidth chosen so that its shoulder_lift kp at home equals the board's shoulder_lift kp (as §3.6 does on the
  planar shoulder).
- `layout_spec(..., arm="ur5e")` resolves the model names on the UR5e. The default stays `"planar_arm"`.
- **Module API** (`robot_controllers.bench.ur5e`): `MODEL_PATH`, `UR5E_JOINTS`, `UR5E_HOME_Q`, `UR5E_TRUTH`,
  `ur5e_feedforward(terms)`, `ur5e_mass_matrix()`, `ur5e_board_config()`, `Ur5ePlant` (the plant interface of
  `PlanarArmPlant`, `name = "ur5e"`) and `ur5e_rungs()`.
- **Rungs.** `Rung.plant` (default `"planar_arm"`) names the plant; `run_episode` builds that plant when no factory is
  passed. Tool metrics use the plant's own forward kinematics (`plant.tool_position(q)`). `ur5e_rungs()` returns the two
  UR5e rungs; they are not in `ladder()`.
  - **Path.** A hold of 0.3 s, then minimum-jerk joint moves W0 → W1 → W2 → W0, with a 0.3 s rest after each:
    - W0 = home;
    - W1 = (0.9, −0.8, 1.0, −1.8, −1.57, 0.6);
    - W2 = (−0.6, −1.5, 1.8, −1.9, −1.2, −0.5).
  - **Effort column.** The nominal `rigid_body` model.
  - **`U1.FreeSpace`:** 1.2 s per move, with R1's gates: tracking ≤ 1°, saturation ≤ 2 %, diverged, faults, timing.
  - **`U2.FastFreeSpace`:** 0.45 s per move, with R2's gates. At 0.45 s the dispatcher's sizing puts the pan joint at
    about 80 % of its cap.
  - The study's move times are (2.0, 1.2, 0.8, 0.6, 0.45, 0.35) s. At 0.35 s the pan joint needs 125 % of its cap: the
    arm's edge, kept on purpose.

### 4.6 The study (`bench/study.py`, CLI `robot-controllers study`, ledger `results/study/results.json`, schema `robot-controllers/study-1`)

**The study layouts** (`STUDY_LAYOUTS`, in this order, by name):

1. `ff=none@none+fb=board_gains@board+la=5.5ms`
2. `ff=trajectory@trajectory+fb=board_gains@board`
3. `ff=trajectory@trajectory+fb=board_gains@board+la=5.5ms`
4. `ff=trajectory@trajectory+fb=board_gains@board+la=5.5ms+interp=secant_mid_ff`
5. `ff=rigid_body@plan+fb=pd@split`
6. `ff=rigid_body@host_measured+fb=ctc@host`
7. `ff=rigid_body@plan+fb=pd@host`

**The arms:** the planar arm (base rungs R2, and R10 for sync) and the UR5e (base U2).

**The dimensions**, one row per (arm, dimension, value, layout, seed):

- **`rate`:** `rate_variant(base, r)` for r ∈ (10, 25, 50, 100, 200, 500, 1000) Hz.
- **`speed`:** `speed_variant(base, m)` at 100 Hz. Planar m ∈ (1.2, 0.8, 0.5, 0.3, 0.2) s; UR5e as §4.5.
- **`rate_speed`:** the grid of both, for layouts 2, 3, 4, 6 and 7.
- **`lookahead`:** layouts 3 and 4 with `lookahead_s` ∈ (0, 1, 2, 3, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8, 10, 12) ms, on the
  base rung at 100 Hz and at 50 Hz.
- **`jitter`:** layout 4 on `bus_variant(base, 0.0055, j)` for j ∈ (0, 0.5, 1, 2, 3) ms, seeds 0–4.
- **`stagger`:** `bus_variant(base, d)` with `d_j = 1.5 + 2.2·j` ms (a one-adapter bus at ~2.2 ms per board), with
  layout 4 four ways:
  - lookahead 5.5 ms (miscalibrated);
  - the scalar mean of d;
  - per-joint d (the truth);
  - per-joint `calibrate_lookahead` (the one-run procedure; the row also carries the calibrated values).

  Each runs at 50 and 100 Hz.
- **`sync`** (planar only): `sync_variant(v)` for the four speeds, all seven layouts, plus layouts 3 and 4 over the
  lookahead list at 0.25 m/s.

**Each row** carries:

- `arm`, `dimension`, `value`, `base_rung`, `rung` (id), `layout` (name) and `seed`;
- every metric, `passed` and the failed gates' labels;
- `per_joint_lag_ms`.

**The summary** answers per arm, from the rows:

- the rate above which layout 4 is within 10 % of its 1 kHz tracking;
- the lookahead that minimises tracking at each rate;
- the tracking cost of ±1 ms of lookahead error;
- the calibrated-vs-true per-joint lookahead error;
- the sync timing and error per layout per belt speed.

**Running it.** Sequential by default; `--workers` for speed, with the cost numbers flagged as in §3.6. The builder runs
it once and commits the ledger.

### 4.7 Write set

The builder writes:

- `models.py`, `controllers/layout.py`;
- `bench/types.py`, `bench/plant.py`, `bench/board.py` (if needed), `bench/loop.py`;
- `bench/ur5e.py`, `bench/models/` (new), `bench/rungs.py`, `bench/layouts.py`, `bench/study.py` (new), `bench/cli.py`;
- `metrics/lag.py` (new), `metrics/names.py`, `metrics/episode.py`;
- `results/study/`, and their own tests.

**`tests/test_study_acceptance.py` is the dispatcher's**, written before the build and read-only to the builder, as is
`tests/test_layout_acceptance.py`.

## Amendment 5 (2026-11-20 night: bus timing, calibration and drift, the grader and `recommend()`, more arms; a barrier, applied in the order below)

Zach, 2026-11-20:
> "this controller then should register a routine to calibrate the delay … our representation of the CANFD should have a
> data sheet nominal value for the delay and stuff. and then we can compare that against reality and of course if that
> begins to change a lot we should be alerted … we start with like feedback given and feedforward given. And we're
> interested in basically like the layout … vary … How good or bad is the feedforward/feedback we are given, Host Rate,
> Speed of trajectories, Whether its running on host/driver, whether its on plan or live … track performance metrics like
> accuracy, impact … fixed target trajectories … a bunch of different controller/driver configurations (that's the
> population) and we basically want to grade them on all of these scenarios … once you tell me what driver you're using,
> and the state of your FF/FB and the host rate … communication rate, I can tell you exactly what the best controller
> is … perhaps if you want to really optimize for less impact, or better collision detection."

After this amendment the controller question is answered by a lookup, not by a new controller: `recommend(setup,
objective)` over a graded ledger.

### 5.1 The arm registry (`bench/arms.py`, committed by the dispatcher with this amendment)

One `ArmSpec` per arm (`bench/arms.py`: `ArmSpec`, `register`, `arm(name)`, `arms()`, `ARM_MODULES`), so every later
section is arm-agnostic. Each arm's module builds its spec and calls `register` at import; `ARM_MODULES` lists them in
display order. The planar arm registers from a new `bench/arm_planar.py` (wrapping `arm.py` / `arm_models.py`), the UR5e
from `bench/ur5e.py`. `layout_spec(..., arm=)`, `run_episode`'s plant choice (`Rung.plant`) and the study read the
registry. Planar and UR5e move onto it with no behaviour change: both acceptance files and both ledgers still reproduce.
`ArmSpec.feedforward(name, model_error)` and `ArmSpec.mass_matrix(model_error)` take a `ModelError` (§5.3); `None` and
`ModelError()` are the nominal model exactly.

### 5.2 Bus timing: nominal, calibrated, monitored (`timing.py`, `metrics/lag.py`, `monitor.py`)

- **`BusTiming`** (`timing.py`, committed with this amendment): `command_delay_s` (one value or one per joint),
  `reply_delay_s`, `jitter_s`, `source`. `BusTiming.from_datasheet(exchange_time_s, devices, *, slot_order,
  command_latency_s, reply_delay_s, source)`: joint j's command lands `command_latency_s + exchange_time_s · (slot_j + 1) /
  devices` after the exchange starts. Plain numbers in: robot_controllers never imports robotparts; the caller passes
  robotparts' datasheet values (the accessor goes in the docstring once the robotparts lane lands it).
  `BusTiming.from_calibration(lags_s, source=)`. Lane A adds `HostTiming.from_bus(bus, rate_hz)` and
  `lookahead_from(bus, count) -> tuple[float, ...]`.
- **The calibration routine** (`calibration.py`: `calibrate_bus(spec_at, rung, *, nominal: BusTiming, method="xcorr",
  lookaheads_s=None, tolerance_s=0.002, seed=0) -> Calibration`):
  - `method="xcorr"`: one run at zero lookahead, `estimate_lag_s(per_joint=True)` → the measured per-joint delay.
    Needs the log's send times to be the real send times (the twin's are; the real arm's logger today stamps the
    exchange's *end*, so on real logs this bounds the delay only to one exchange, about 17 ms: §5.9);
  - `method="sweep"`: one run per scalar lookahead in `lookaheads_s` (default: the nominal's mean + {−3, −1.5, 0, +1.5,
    +3} ms); measured = the lookahead with the lowest `tracking_p95_deg` (scalar, applied to every joint). Works on any
    log the bench can score, real ones included;
  - returns `Calibration(measured: BusTiming, nominal: BusTiming, delta_s: tuple, within: bool, method, why: str)`,
    `within` = every |delta| ≤ `tolerance_s`.
  WHY a routine and not only live: a clean run gives the delay at once; the monitor then only has to notice a change.
- **Two numbers, not one (dispatcher, after lane A).** On a slow servo loop the joint's own friction-driven lag reads as
  delay: UR5e wrists track best looking 10–14 ms ahead on a 5.5 ms bus. So a calibration reports both:
  - **the bus delay** (`calibrate_bus(..., friction=True)`): what gets compared with the datasheet and watched by the
    monitor, because the datasheet says nothing about friction;
  - **the best lookahead** (the plain fit, the default): what the controller samples ahead by, because it tracks best
    (UR5e 0.225° vs 0.338° at the true 5.5 ms).
  ~~The population's "calibrated" lookahead (§5.5) is the best lookahead~~ **Superseded by the first full grade
  (2026-11-20, lane B2, 1296 rows):** at 50 Hz with the secant velocity, the plain fit over-advances and the friction-aware
  bus delay tracks better on 3 of 4 arms (P4s base, tool p95: planar 1.58 → 1.36 mm, UR5e 4.65 → 1.80 mm, pendulum 15.98 →
  11.61 mm; five-bar a wash, 12.05 vs 12.08 mm). Friction lag is not a pure delay, so sampling ahead by it adds error
  elsewhere. So the population's "calibrated" lookahead is the **friction-aware bus delay**; every grade row still records
  both. Known limit: on the pendulum the joint's own lag swamps a 1.25 ms bus (xcorr reads 25 ms plain, 19.75 ms friction-
  aware; the true-bus lookahead tracks 5.48 mm), so a single high-friction joint should be calibrated by the sweep.
- **The live monitor** (`monitor.py`: `LagMonitor(expected: BusTiming, *, lookahead_s=0.0, window_s=2.0, step_s=0.5,
  alert_s=0.002, confirm=2)`): pure and streaming. `update(t, q, sent_t, ref_position) -> list[LagEvent]` takes the new
  plant samples (t, q) and the new host ticks (sent_t, ref_position) since the last call. Every `step_s` it estimates each
  moving joint's lag over the last `window_s`; the measured *delay* is that lag plus the joint's lookahead in use. It emits
  `LagEvent(t, joint, expected_s, measured_s, kind="drift"|"recovered")` when |measured − expected| > `alert_s` for
  `confirm` windows in a row (and "recovered" when it comes back). A joint that did not move in the window (< 0.1° peak
  to peak) is skipped, never alerted on. The monitor never changes the controller: it reports. (Re-calibrating
  automatically is a later decision; an alert is what Zach asked for.)
- **A changing bus in the twin:** `HostTiming.command_delay_steps: tuple[(t_s, delay_s | tuple), ...]` (default ()):
  from each t on, commands sent use that delay. Defaults reproduce today.

### 5.3 What the controller is given, and how good it is (`models.py`, committed with this amendment)

- **`ModelError(scale, seed, friction_scale)`**: each link's mass and inertia in the *model* × `link_factors(count)` (1 ±
  scale, a fixed sign pattern from `seed`), friction × `friction_factor`. On a MuJoCo arm the links are the bodies that
  carry a joint, in model order (`body_mass`, `body_inertia`), friction is `dof_frictionloss` and `dof_damping`, and the
  rotor `armature` stays as it is (it's the drive's, not the link's). The planar arm's links are link 1 and link 2 (the
  tool's mass rides with link 2). The plant (the truth) never changes: only what
  the controller is told. Every arm applies it to its own model (closed form or a private MuJoCo copy), links in its body
  order.
- **Feedback quality:** `gain_scale` multiplies the arm's board kp and kd (`scaled_board(board, gain_scale)`, lane A).
- **`DriverCaps`** (`board_pd`, `per_tick_gains`, `feedforward_field`, `max_rate_hz`; `can_run(layout)`), `MOTEUS` =
  all of it.

### 5.4 Fixed targets and scenarios (`bench/targets.py`, `bench/scenarios.py`)

- **`Target`** (`bench/targets.py`): `id` (`<arm>/path@slow|nominal|fast`, `<arm>/calibration`, `<arm>/collision`),
  `arm`, `kind` ∈ {path, calibration, collision}, `speed`, `rung() -> Rung` (its plant, its script, gates and duration;
  100 Hz host by default) and `params` (peak joint and tool speed). The three path targets are one frozen path time-scaled.
  `calibration` moves every joint at least 5° (a smooth multi-joint sine sweep). `collision` is the nominal path with a
  hard stop (a joint range limit) on its most-moving joint, half way along that joint's travel. Lane A gives planar and
  UR5e their targets (R2's path and U2's path at three speeds); lane B1 gives its two arms theirs.
- **`Scenario`** (`bench/scenarios.py`, frozen): `arm`, `target` (a target id), `host_rate_hz`, `bus: BusTiming`,
  `model_error: ModelError`, `gain_scale`, `axis` (which grid axis it belongs to, "base" for the base) and `rung() ->
  Rung`. Its `id` is readable, e.g. `bam_fivebar/path@nominal·50Hz·bus=stagger±1ms·ff±10%·gains×1`.
  `base_scenario(arm)` and `grid(arm) -> tuple[Scenario, ...]` (the base first).
- **The base scenario per arm** (`axis="base"`): `path@nominal`, 50 Hz (the rig), the datasheet bus, `ModelError(0.1)`,
  gains ×1. The datasheet bus is `BusTiming.from_datasheet(per_device_s × devices, devices, slot_order=joint order,
  source="datasheet:…")` with devices = the arm's joint count and `per_device_s` the fdcanusb's datasheet exchange time
  per device from robotparts (the robotparts lane names the accessor; the source string names its part id and release).
  Until robotparts carries a sourced number, `per_device_s` = 1.25 ms (mjbots: fdcanusb about 800 exchanges/s with one
  moteus) with `source="datasheet:mjbots (fdcanusb ~800 Hz, one device)"`.
- **The grid** (`axis` names in brackets; one axis at a time around the base, plus one 2-D grid):
  - [speed] slow, fast;
  - [rate] 25, 100, 200 Hz;
  - [model_error] 0, 30 %;
  - [gains] ×0.5, ×2;
  - [bus] ideal (5.5 ms every joint), the rig as measured (2.2 ms per board in turn: seven boards in ~15.5 ms), the rig
    + ±1 ms jitter;
  - [event] `collision`; and, planar only, the belt contact R3 at 0.10 m/s;
  - [rate_error] the 2-D grid host rate {25, 50, 100, 200} × model error {0, 10, 30 %} at nominal speed (what
    `recommend` interpolates over).

### 5.5 The population (`bench/population.py`)

`POPULATION`: the 16 config ids in the table's order (`P1`, `P2`, `P2s`, `P3`, `P3s`, …, `P7s`, `P8`, `P9`, `P10`; the `s`
suffix = `secant_mid_ff`), `REAL_SAFE = ("P2", "P4", "P4s", "P5s")`, and `config_spec(config_id, scenario, calibration=None)
-> ControllerSpec`, which builds the `layout_spec` on the scenario's arm with that scenario's model error and gains.
Every config is a `layout_spec` with one more knob, `lookahead_mode` ∈ {"none", "nominal", "calibrated"} (nominal =
the scenario's datasheet `BusTiming`; calibrated = `calibrate_bus` on that scenario's arm, bus and rate, run once and
cached per scenario). The population (each with `interpolation` ∈ {tangent, secant_mid_ff} where it applies):

| # | feed-forward | feedback | lookahead |
|---|---|---|---|
| P1 | none | board PD | calibrated |
| P2 | the trajectory's column (as built) | board PD | none |
| P3 | model at plan time | board PD | nominal |
| P4 | model at plan time | board PD | calibrated |
| P5 | model + Coulomb at plan time | board PD | calibrated |
| P6 | model at the host, measured state | board PD | calibrated |
| P7 | model at plan time | computed-torque gains re-sent each tick | calibrated |
| P8 | model at plan time | host spring + board damper | none |
| P9 | model at the host, measured state | computed torque on the host | none |
| P10 | model at plan time | PD on the host | none |

×2 interpolation for P2–P7 → 16 configs. ~~The real arms run only P2, P4 (tangent and secant) and P5 (secant)~~
**Amended after the grade (2026-11-20):** the real arms run every config whose feedback the board closes and that has a
feed-forward: P2–P7 in both interpolations (`REAL_SAFE`). Never P1 (no feed-forward: the arm sags), P8, P9 or P10 (feedback
on the host, which saturated the boards at 50 Hz in every sim). WHY widened: the first list was a guess; the grade's best
accuracy on three arms was P7 / P7s (gains re-sent each tick, still closed by the board; moteus takes kp/kd scales with
every command) and on the pendulum P3s, neither of which the guess allowed.

### 5.6 The metrics and objectives

- Existing: `tracking_p95_deg`, `tool_p95_mm`, `saturation_share`, `fb_share_lf_pct`, `host_duty_pct`,
  `wire_bytes_per_s`, `contact_peak_n` (planar belt), `tracking_lag_ms`.
- **Collision** (on the collision target only; units: ms, N·m, and "" for the margin): the residual is the feedback torque (board PD term + host feedback) per
  joint over its cap, low-passed at 50 Hz, max over joints. The threshold is 1.25 × the same config's max residual on the
  same scenario *without* the stop.
  - `collision_detect_ms`: first contact → first threshold crossing (None = never: a fail);
  - `collision_peak_nm`: the stop's largest constraint torque before detection (the impact);
  - `collision_margin`: max residual during contact / threshold (higher = easier to tell apart).
  WHY the controller's own nominal run sets the threshold: a better model leaves less residual in free motion, so the
  same stop stands out sooner; that's the link between feed-forward quality and collision detection.
- **Objectives** (`OBJECTIVES`): `accuracy` (tool_p95_mm, then tracking_p95_deg), `impact` (collision_peak_nm, planar
  also contact_peak_n), `collision_detection` (collision_detect_ms, then collision_margin), `cost` (host_duty_pct, then
  wire_bytes_per_s), or a dict of weights over normalised ranks. Gates as today (a config that fails a gate in a
  scenario can't be recommended for it).

### 5.7 The grader and `recommend()` (`grade.py`, CLI `robot-controllers grade` / `robot-controllers recommend`)

- `grade.run_grade(arms=None, *, workers=2)` → `results/grade/results.json` (schema `robot-controllers/grade-1`): `rows`
  (arm, scenario id, axis and fields, config id, metrics, passed, failed gates, the calibration used, `source`:
  "sim" | "real") and `summary[arm]`: the best config per (scenario, objective) and a per-config grade card (how often it
  is best or within 10 %).
- `grade.run_scenario(config_id, scenario) -> dict`: one ledger row (the grader's unit; calibrates first when the config
  needs it, caching per (arm, bus, rate)).
- **`recommend.recommend(setup: Setup, objective="accuracy") -> Recommendation`**:
  - `Setup(arm, host_rate_hz, bus: BusTiming, feedforward: str, model_error: float, driver_caps=MOTEUS, gain_scale=1.0,
    speed="nominal", joint_count=None)` (`joint_count` lets an arm the ledger has never seen be matched);
  - returns `Recommendation(controller: ControllerSpec | None, config: str | None, expected: dict, runner_up, why: str,
    evidence: list)`: the nearest graded scenario on (arm, rate, error, speed, bus), the best passing config the caps
    allow, its metrics there, and one plain-English reason; `controller=None` with the reason when no config fits;
  - an arm not in the ledger → the nearest arm by joint count, and `why` says "nearest".
- CLI: `robot-controllers recommend --arm bam_fivebar --rate 50 --ff-error 0.1 --objective accuracy` prints the answer.

### 5.8 Two more arms: BAM's five-bar and the 1-DOF pendulum (lane B1; additive files only)

Vendored the way the UR5e was: a bare MJCF, the identified constants, a plant on the same board model, the models.
Sources (read them; copy constants, cite file:line in WHY comments):

- **`bam_fivebar`** (`bench/fivebar.py`, `bench/models/bam_fb_v2_bare.xml`): joints `j1 j2 c1 w1 w2 w3` (CAN 11–16).
  - The model: bam_pid_tunning's `plants/bam_fb_v2.py` `reduced_mjcf()` output (bundle 09374d7, geoms removed), the
    five-bar closed by its one `connect` equality (passive `revolute_8` / `revolute_34`), stiffened as `ArmSim` does
    (`plants/mujoco_arm.py`: solref 0.002). The plant commands and logs the six actuated joints only.
  - Truth per drive (`bam_fb_v2.py` DRIVES, lines ~97–129): armature, Coulomb, caps (12.5 N·m five-bar, 1.02 wrist),
    as-found board gains (kp 200/144/200, kd 4/8/4; wrist kp 75, kd 0.75; ki is not modelled), encoder 163840
    counts/rev, gear 10. The twin's bus: 5.5 ms down, 1.5 ms up (`bam_fivebar/plant.py` RACK_BOARD) as the twin
    nominal; the datasheet stagger for the real bus comes from §5.2.
  - Feed-forward: closed-chain inverse dynamics on the actuated joints (τ_act from MuJoCo's `mj_inverse` on the full
    coordinates with the closure solved for the passive joints, as `bam_arm_fb_sim/kin.py` does; least squares over τ
    and λ as `ArmSim` does for gravity). `gravity`, `rigid_body`, `rigid_body_coulomb`; `ModelError` on the private copy.
- **`pendulum`** (`bench/pendulum.py`, its MJCF from `bam_rack_twin/twin.py` `bare_hinge_xml`): one joint `can11`,
  board frame, the twin's truth (`arm_motion_bench/baselines/pendulum_sim.py` ~84–89: G 4.42266, bottom 0.2578, J 0.12011,
  Coulomb 1.12, viscous 0.0874, torque scale 1.04), cap 12.6 N·m, board kp 400 / kd 8 (deployment record), encoder 14-bit
  through 10:1. Feed-forward (physical N·m): `pendulum_ff.FF_MODEL`, identified in board torque (G 4.113, bottom 0.253,
  J 0.1057, Coulomb 0.612·tanh(qd/0.05), viscous 0.0814; kept as `IDENTIFIED_IN_BOARD_TORQUE`) × the kt scale it was
  identified under, `IDENTIFIED_KT_SCALE` 1.04 (moteus' kt belief 8.27/Kv 113 = 0.0732 N·m/A at the rotor; the true
  kt ≈ 0.761 N·m/A at the output) = G 4.278, J 0.1099, Coulomb 0.637, viscous 0.0847, as `rigid_body_coulomb`;
  `rigid_body` without the Coulomb term; `gravity` the G term alone. `PendulumPlant(kt_scale=1.04)` is the driver
  edge: `write` sends the feed-forward ÷ kt_scale, so the board sees exactly the numbers it saw before.
- **Targets** for both are copies of arm_motion_bench's frozen tapes (the BAM FB workspace v2 `dev000` path; the pendulum
  v2 task the real showcase ran), resampled onto the bench's grid, so a real log of the same tape compares one to one.
- Both register through `ARM_MODULES` (lane B1 adds its two entries; nothing else in the registry changes).

### 5.9 Real runs: only through the rig's own owner

robot_controllers never drives hardware. Lane B2 writes `real/requests.py` (export, per real station, a run request in
arm_motion_bench's bundle terms: the target, the configs, the rate) and `real/import_fullarm.py` (read a `fullarm_jtc` run
folder + its bundle's `samples.npz` into an `EpisodeLog`: q in the plan's joint frame through the report's `board_map`,
ref = the bundle's `q_reference` on the JTC's clock; `import_fullarm_run(run_dir, bundle_dir) -> (EpisodeLog, Rung)`), so
the metrics and the sweep calibration run on real logs
unchanged (`source: real` rows in the grade ledger).

- **Only the board-side configs run on real** (P2, P4 tangent and secant, P5): every host-side feedback law saturated
  the boards at 50 Hz in every sim.
- **The logger needs per-board times for one-run calibration.** The first real log analysed (2026-11-20, `fullarm_jtc`,
  model FF + 5.5 ms lookahead, 0.5 speed, 17.0 ms ticks) bounds the residual lag only to the exchange: −6 to +11 ms,
  because each row is stamped at the exchange's end and the boards answer at different points inside it. Ask: stamp the
  exchange start and the board order (or each reply's time). Until then the real calibration is the sweep.

### 5.10 Lanes, order and write sets

- **Lane A (the barrier, first, robot_controllers `main`)**: §5.1 wiring (`bench/arm_planar.py`, registry use in
  `layouts.py`, `loop.py`, `study.py`, `ur5e.py`), §5.2 (`calibration.py`, `monitor.py`, `HostTiming.command_delay_steps`,
  `HostTiming.from_bus`, `lookahead_from`, `plant.py`), §5.3 per-arm `ModelError` for planar and UR5e (`arm_models.py`,
  `ur5e.py`), `scaled_board`, CLI `robot-controllers calibrate`; and the `Target` type (`bench/targets.py`) with the
  planar and UR5e targets, including the collision target's hard stop (a `Scene` option every plant honours:
  `stops: tuple[(joint_index, angle_rad, side), ...]`, a stiff joint-range limit on one side). Acceptance:
  `tests/test_timing_acceptance.py`.
- **Lane B1 (in parallel with A, its own worktree, additive files only)**: §5.8 (`bench/fivebar.py`, `bench/pendulum.py`,
  `bench/models/*`), plus their two `ARM_MODULES` lines at merge. Acceptance: `tests/test_arms_acceptance.py`.
- **Lane B2 (after A lands)**: §5.4–5.7 and §5.9 (`bench/scenarios.py`, `bench/population.py`,
  `metrics/collision.py`, `metrics/names.py`, `grade.py`, `recommend.py`, `real/`, CLI `grade` / `recommend`,
  `results/grade/`). Runs the grade once every arm is registered. Acceptance: `tests/test_grade_acceptance.py`.
- The three acceptance files, `models.py`'s `ModelError` / `DriverCaps`, `timing.py` and `bench/arms.py` are the
  dispatcher's, committed before the build. Builders extend `timing.py` / `arms.py` only where this section says so.
- **The arm-powered rule binds every lane** (arm_motion_bench CONTRACT v3.8): while
  `/home/bam/arm_motion_bench/outputs/ARM_POWERED` exists, or `rackq list` shows a job RUNNING, no pytest pool, sweep or
  grade starts; finish the step in hand at 1 worker and wait. Always `taskset -c 2-5,16,17`, at most 2 workers.



## Amendment 6 (2026-12-01: force-controlled surface following and the surface step; additive)

Zach, 2026-12-01: *"drag your hand along the surface like a spring"* (as scrubbing robots do), *"not position control
along the surface normal — keep a set normal force"*, and *"surface step detection"* inside the controller: a step
(the surface ends or drops away: a jump in height, a loss of force) is a named event, after which the controller
stops chasing the surface down instead of falling. Proof: videos of the UR5e + Robotiq in MuJoCo (table slide,
table edge, column edge) and a continuous-sweep belt calibration compared with the point touches.

1. **`surface_following_controller`** (`controllers/surface_following.py`), box `PoseTrajectory → ServoCommand`,
   runs_on host. Hybrid force/motion in admittance form on the joint position reference: normal speed = (f − f_set)/D
   plus the surface model's slope fed forward, contact lost → descend at the search speed, never below the fitted
   surface minus `max_drop_m`; tangential axes and orientation tracked by damped-least-squares differential IK;
   output position + velocity to the board's PD with a gravity feed-forward (`config.feedforward`). The arm's
   kinematics are a pure function in its config (`Kinematics`: q → position, rotation, 6×n jacobian), as §3.1.
2. **`observe_wrench(wrench)`** — an optional method beside `tick`, as `replace_input` is: the tool's external wrench
   (force N, torque N·m) in the tool frame, as the wrist F/T reads it (untared). A loop that has an F/T calls it
   before each `tick`. WHY a method and not a field of the state: `tick(state: JointState, dt)` is robot_msgs'
   `JointController` protocol, unchanged; a controller without it never sees a wrench.
3. **`SurfaceStepDetector`** (same module, usable alone on a recorded trace): a running least-squares line of the
   contact height over the last `window_m` of travel (samples with the force in its good band); level until the
   window spans half its length. Step down = force < `loss_fraction`·f_set AND height < fit − `step_tolerance_m`
   for `debounce_s`; step up = the mirror with `rise_fraction`. Event `surface_step` with the edge (last good
   contact + `tip_extent_m`), the surface height there and the jump.
4. **Bench** (`bench/surface.py`): `Ur5ePlant` with a mounted scene (`model_factory`) — the vendored UR5e and its
   truth, a closed Robotiq 2F-85 as one rigid body with a rounded tip, a wrist F/T (MuJoCo force + torque sensors,
   σ 1 N noise), the RTDE bus (500 Hz, 1 ms each way), encoder 2^20 counts (2^14 dithered against the surface),
   and the surface's Coulomb friction applied by the plant (frictionless MuJoCo contacts), as amendment 1.5 did for
   the planar belt. Scenes `table_slide`, `table_edge`, `column_edge`, `slope`; rungs `SURFACE_RUNGS`
   (SF1.TableSlide, SF2.TableEdge, SF3.ColumnEdge, SF4.GentleSlope) with their gates, frozen with
   `tests/test_surface_acceptance.py` before tuning. Not in `ladder()`: the bench's host loop is JointTrajectory-shaped.


## Amendment 7 (2026-12-01: the force controller and the follow-surface skill, split; replaces amendment 6 §1 and §3)

Zach, 2026-12-01: *"the impedance/admittance force controller is a separate, general thing many tasks can use; follow
surface is one particular skill that uses it in a particular way."*

1. **`force_admittance_controller`** (`controllers/cartesian_admittance.py`, `CartesianAdmittanceController`), box
   `PoseTrajectory → ServoCommand`, replaces `surface_following_controller` (removed; its last commit is `82bc2e6`). The
   law only: position on every axis but one; along the force axis (any unit direction, world) the commanded coordinate
   moves at (f − f_set)/D plus the reference velocity's component, clipped, with an optional floor. No approach phases,
   paths, surfaces or steps. Two faces: `tick(state, dt)` follows its PoseTrajectory in time with
   `config.force_axis` / `config.force_n`; `command(state, dt, AdmittanceSetpoint)` is driven by a skill per tick.
   `observe_wrench` (amendment 6 §2) is unchanged. (The name `cartesian_admittance_controller` stays the planned
   JointTrajectory-box entry.)
2. **The step detector and everything surface-specific** (approach, landing, the slide, the bounded drop, the step event,
   the re-check) moved to robot_skills `skills/contact/follow_surface.py`. robot_skills is layer `outer`, this package
   `leaf`: the skill imports the controller, never the reverse.
3. **Bench** (`bench/surface.py`): scenes are planes of any orientation (`plane_scene(about_x, about_y)`, `wall_scene`)
   with a normal and an edge point; `run_surface(scene, driver_factory=...)` runs any driver (default: the controller
   alone, `press_and_slide`); metrics come from MuJoCo's truth and the driver's named events. Rungs here are the
   controller's: `AC1.PressAndSlide` (SF1's gates) and `AC2.WallPressAndSlide`; SF2-SF4 and the angle suite are the
   skill's (robot_skills tests).


## Amendment 8 (2026-12-02: the next trajectory handed over ahead of time, `submit`; additive)

Zach, 2026-12-02 (Daily Note "Improving Pick loops"): *"JTC just blends between Trajectories"*,
*"send trajectories that will kick in at future points"*, *"turn on a checker so it will reject if too far away"* (the
note itself spells it "to far"). The controller stays an executor: it is given a trajectory from above, ticks against
feedback and reports. Which trajectory comes next, and what to do when one is refused or the arm is done, is decided by
the layer above it (a behaviour tree ticked before it in the same period); the controller holds no plan, guard or
branch. Reference semantics: ros2_control's joint_trajectory_controller, trajectory replacement
(<https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html>). All of it is on
the plain `JointTrajectoryController` (`controllers/joint_trajectory.py`) and additive.

1. **`submit(trajectory, *, at_s=None, name="", measured=None) -> Submission`**, a frozen dataclass
   `(accepted, reason, detail, at_s, replaced)`. A refused submit changes nothing and never raises. `reason` is `""` when
   accepted, else one of a closed set: `in_the_past`, `discontinuous_position`, `discontinuous_velocity`,
   `start_far_from_measured`, `aborted`, `bad_trajectory`; `detail` says it in words (which joint, how far).
   - `at_s` is a time on the ACTIVE trajectory's clock, the axis `clock_s` reports, at or after `clock_s`. It may lie past
     the active trajectory's end: the end sample is held at rest until then. A time before the clock, or one that is not
     finite, is `in_the_past`: the whole trajectory is refused.
   - `at_s=None` is the next tick, at the trajectory's t = 0, as `replace_input` (bit for bit while `blend_s` is 0).
   - The trajectory must have the active trajectory's joints in the same order, else `bad_trajectory` (as is `None` or
     anything that is not a non-empty `JointTrajectory`).
   - One pending slot: an accepted submit replaces the one waiting (`replaced` names it). `cancel_pending() -> bool`
     drops it and the active trajectory runs on. `replace_input` drops it too: it was timed on the clock that call
     restarts.
2. **Activation is time-exact.** On the tick whose clock crosses `at_s` (within 1e-9 s of round-off) the new trajectory
   is sampled at `clock - at_s`, not at 0, and `clock_s` becomes that: the new trajectory's own clock, on which later
   `at_s` values are given. WHY: the layer above may decide on any tick before `at_s` and the switch costs no timing
   error, so a tree ticking at the controller's own rate loses nothing by sitting above it.
3. **Checks, each switched on by a config field whose None means off** (error <= tolerance per joint; one value or one
   per joint): `continuity_tol_rad` and `continuity_tol_rad_s` compare the trajectory's first sample with what the
   controller will be commanding at `at_s`; `start_tolerance_rad` compares it with the measured state passed as
   `measured=` (a start from rest; joints selected by name). A submit for the next tick has no instant to compare at, so
   only the `measured=` check applies to it.
4. **`predicted_state(at_s) -> PredictedState(position, velocity, acceleration)`** (a named tuple, joints in the
   trajectory's order): what the controller will command at `at_s` on the active clock as things stand. The active
   trajectory there, its end sample at rest after it ends, the pending trajectory from its switch time on, a blend mixed
   in, the hold after an abort. Acceleration is the trajectory's own if it carries one, else the slope of its
   velocities. A planner plans the next trajectory from it, so the switch is continuous by construction and the checks
   only confirm it.
5. **Opt-in blend**: config `blend_s` (default 0.0 = the exact switch of 2). With `blend_s > 0` every submitted
   trajectory is cross-faded in over `blend_s` with the C2 smoothstep weight w(s) = 10s^3 - 15s^4 + 6s^5, s = tau /
   blend_s, tau = time since the switch. What was being commanded keeps running underneath (the old trajectory on its own
   clock, holding its end at rest; a fade still in progress under it too, so switches that overlap never step):
   q = (1 - w) q_old + w q_new, and the velocity command is its time derivative, (1 - w) v_old + w v_new +
   dw/dtau (q_new - q_old). Feed-forward effort is faded with the same weight. `done` waits for the fade; the path
   tolerance watches the blended reference. `replace_input` and the first trajectory after an abort are never blended.
   The fade also bends a switch that was already continuous, so a caller that plans from `predicted_state` keeps 0.
   At most 4 fades run at once (`MAX_FADES`), see "Fades are bounded" below.
6. **Status for the layer above, as data**: `status` (of the active trajectory: `running` / `done` / `aborted`; there is
   no `idle`, the plain controller is always built with a trajectory), `clock_s`, `time_remaining_s`, `active_name`
   (`""` unless a submit named it), `pending` (`(name, at_s)` or None) and `drain_events()`: frozen
   `TrajectoryEvent(kind, name, clock_s, reason, detail)` since the last call, kinds `activated` (the new active one),
   `replaced` (the pending one dropped), `refused` (the submit refused, with its reason), `done`, `aborted`. An undrained
   backlog keeps its newest 1024 events.
7. **Report and wait.** When the active trajectory ends with nothing pending the controller holds its last sample at
   rest and reports `done`; nothing else happens until the layer above submits. After an abort it holds where the arm was
   measured: a pending trajectory is dropped (a `refused` event, reason `aborted`), a submit with `at_s` is refused
   `aborted` (no clock is running to time it on), and a submit with `at_s=None` is accepted, as `replace_input` is.
8. **The law is unchanged.** With `submit` never called every command is bit for bit what it was (golden digests recorded
   at `e078b8d`, `tests/test_acceptance_submit_law_unchanged.py`), `replace_input` is unchanged, and a tick costs the same
   (13.4 us before and after, six joints, this machine). The C++ twin (`JointTrajectoryControllerCpp` and its header) is
   not extended in this lane: it keeps the law of §2 and has no `submit`; `tests/test_cpp_parity.py` still holds it to
   the Python law.
9. **One implementation of the switch.** `controllers/_switching.py` holds the commanded state of a trajectory at a time,
   its acceleration, the continuity check and the overshoot a tick carries past a switch time.
   `BranchingJointTrajectoryController.splice` and `submit` both call it, and agree on refusals, predictions and commands
   bit for bit (`tests/test_acceptance_submit_shared_helpers.py`); the branching controller's own tests are untouched.

Where this differs from the stock controller, on purpose:

- Stock drops a new trajectory's points that lie in the past and runs the rest; here a past `at_s` refuses it whole, as
  `splice` does. A caller that is late re-plans from a later `predicted_state`.
- No bridge. Stock samples the old trajectory at the handoff and interpolates from that point to the new trajectory's
  first point. Here nothing is interpolated between the two: a trajectory whose first sample is at t > 0 holds that first
  sample's position from the switch until its own clock reaches it, so with `blend_s` 0 the command steps there unless
  the caller planned from `predicted_state` (the continuity check, when on, refuses the step). The blend of 5 is the
  only shaping the controller does.
- No partial goal. Stock, with `allow_partial_joints_goal`, takes a goal for a subset of the joints while the others
  keep their old waypoints, and it sorts a goal's joints into its own order (`sort_to_local_joint_order` in its source).
  Here a submit whose joints differ from the active trajectory's in set or in order is refused `bad_trajectory`: every
  trajectory names every joint, in the one order.
- Stock has no check against the measured state; `start_tolerance_rad` follows MoveIt's `allowed_start_tolerance`.

Decided in the build, where the brief left it open:

- **A replacing submit is checked against the active trajectory**, not against the pending one it replaces: with one
  slot the pending trajectory never runs once the new one is accepted, so the active trajectory (or its hold) is what the
  arm is on at `at_s`. `predicted_state` still follows the pending one, which is what will run if nothing more is sent.
- **`status` is the active trajectory's.** It reads `done` while another one waits past its end; `pending` and
  `active_name` say the rest, so "my trajectory finished" is `active_name == mine and status == "done"`.
- **Fades are bounded** (round 2, same day). Up to 4 overlapping fades (`MAX_FADES` in `controllers/_switching.py`) are
  mixed exactly as 5 says. A blended switch that arrives while 4 are still running lets go of the fade it interrupts
  instead of stacking on it: of that fade's two sides the one carrying less of the command is dropped (the trajectory
  just switched to while its weight is under a half, else everything it was fading from), and the side kept is shifted
  by the constant gap to the command at that instant, which then fades out with it. The position and feed-forward never
  step, the newest trajectory is still exactly what is commanded `blend_s` after its switch, and a tick costs the same
  however often submits come. The commanded velocity steps by the weight dropped times the two sides' velocity
  difference, which for a submit every tick is w(dt / blend_s) of it. WHY: a tree that re-submits every tick with a long
  blend deepened the chain by one fade per tick, so a tick's cost grew with the submit rate and `tick` raised
  RecursionError near 500 of them. WHY the interrupted fade and not the oldest: the newest trajectory has had no time
  to gain weight, so dropping it changes nothing, and the older fades run to their ends and make room (under submits
  that never pause the command is at most about one `blend_s` behind); freezing the oldest instead would keep the arm
  on the first trajectory for as long as submits keep coming.

Acceptance: `tests/test_acceptance_submit_*.py`, written and committed before the build (`2184117`) and read-only to it;
its open details are tabled in `tests/test_acceptance_submit_README.md`. Round 2 added
`tests/test_acceptance_submit_r2_*.py` (`2d16790`, before the fix): a storm of overlapping fades, tolerances inclusive
at the boundary, an abort dropping the pending trajectory, and the two differences from stock above. The builder's own
cases (overlapping fades and their bound, the prediction during a fade, aborts and the pending slot) are
`tests/test_joint_trajectory_submit.py`.

> **Two amendments numbered 9 (merged 2026-12-04).** Two branches each added an "Amendment 9" on 2026-12-02. The touch ladder's is **Amendment 9T** below; the C++ twin series keeps 9 to 13, the numbers its code and tests cite. Nothing in either was changed by the merge.


## Amendment 9T (2026-12-02: a trajectory that carries stiffness, its controller, and the five-bar touch ladder; additive; ruler written before the build)

Zach, 2026-12-02 (Daily Note, "Turning off the descent guard"): *"Concretely I think this is just about having another
controller we can use beside the JTC. And then we can have JointTrajectory Type that aloows for these stiffness
information to be added. That bigger type of message we can always reduce to the normal joint trajectory one."* ·
*"we want to protect our gear boxes.. so like what is the maximum force mabye the joints are feeling? the normal
contact force is good to proect the obejcts in contact."* · *"Success means we have done the nessary things so its safe
to turn off the descent guard and we are now able to robustly pick faster!"*

Why (vault: `Projects/BAM Robotics/Notes/Turning Off the Descent Guard — Sharpened Thinking and Plan (2026-12-02).md`,
rung 1 of its plan): the first hit of a touch is set by touch speed and the mass behind the tip, and no controller
changes it; the press after it is set by stiffness and the torque cap, which this controller sets; the gear torque
follows from both. This amendment builds the type's player and the sim that measures all three on the five-bar, side by
side with the JTC as deployed. Nothing here touches hardware.

### 9.1 The type (robot_msgs, its own ruler)

`robot_msgs.trajectory.CompliantJointTrajectory`, specified and tested in robot_msgs (branch
`claude/compliant-trajectory`, `tests/test_compliant_joint_trajectory.py`, `docs/DESIGN.md` "Compliant joint
trajectory"). What this package relies on: it wraps a `JointTrajectory` (`trajectory`; `nominal()` returns it
untouched); optional per-sample, per-joint `stiffness` (N·m/rad), `damping` (N·m·s/rad), `max_effort` (N·m), each
`(N, J)`; a `None` column = the board's configured value, a NaN cell = that joint's board default at that sample, as
`ServoCommand`; `gains_at(t, extrapolate=)` → `(stiffness, damping, max_effort)`, each `(J,)` or `None`, linear between
samples, a sample's own value at a sample time, NaN strictly between two samples when either neighbour is NaN.

### 9.2 `compliant_trajectory_controller` (`controllers/compliant_trajectory.py`)

- `CompliantTrajectoryController(message, config)`, `message` a `CompliantJointTrajectory` or a plain
  `JointTrajectory`; `config` a **`JointTrajectoryConfig`** (the JTC's own: path tolerance, `max_effort_nm`, the submit
  checks, `blend_s`; no new field).
- **The law is the JTC's, exactly**: the same clock (`TrajectoryClock`), sampler (`TrajectorySampler` on `nominal()`),
  hold at rest after the end, path-tolerance abort and hold, `replace_input`, `submit` (amendment 8: `at_s`, the
  checks, the pending slot, `blend_s`, `predicted_state`, `status`, `clock_s`, `time_remaining_s`, `active_name`,
  `pending`, `drain_events`), the same refusals for the same inputs. A submit or `replace_input` takes either type; a
  `CompliantJointTrajectory` is checked as its `nominal()` is. The JTC has no lookahead or velocity mode (those are
  `LayoutController`'s, amendments 3-4), so neither has this one.
- **Plus, each tick, the three columns into the command.** With `s` the time the JTC samples the active trajectory at
  (its own clock, the end held):
  - `stiffness`, `damping` = `gains_at(s, extrapolate="clamp")` of the active trajectory; a column it does not carry is
    `None` in the command (the board's configured gains); a NaN cell goes out as NaN (that board's default).
  - `max_effort` per joint, with `c` = the config's `max_effort_nm` (NaN when None) and `m` the column's sample: `m` where
    `c` is NaN, `c` where `m` is NaN, `min(m, c)` where both are numbers. WHY min: the config's cap is the deployment's
    safety cap and a trajectory may lower it, never raise it. With no column and `max_effort_nm=None` the field is
    `None`, as the JTC sends.
  - Columns are **not** faded: with `blend_s > 0` position, velocity and feed-forward fade exactly as amendment 8.5 says;
    the columns are the newest active trajectory's from its switch tick on (sampled on its own clock). WHY: the type
    does not know a board's default, so a NaN cell cannot be mixed; softening is always safe, and a planned ramp is the
    trajectory's job.
  - After the end: the last sample's columns, held with the position. After a path-tolerance abort: the hold command
    carries the columns sampled at the abort tick (latched with the position).
- **Parity gate (acceptance):** for a plain `JointTrajectory`, and for `CompliantJointTrajectory.plain(trajectory)`,
  every `ServoCommand` equals `JointTrajectoryController`'s for the same input and config, field for field (`==`, NaN
  equal to NaN, `None` only to `None`), tick for tick, with irregular dt, through `replace_input`, `submit` (with and
  without `at_s`, with a blend, a refusal and a replacement), the end hold and a path-tolerance abort; and so are
  `status`, `clock_s`, `pending`, `active_name`, `predicted_state`, every `Submission` and the drained events. With
  columns, position, velocity and feed-forward still equal the JTC's on `nominal()` tick for tick.
- **Registry:** `compliant_trajectory_controller`, box **`JointTrajectory → ServoCommand`**, `runs_on="board"`,
  `variant_of="joint_trajectory_controller"`, `config_target` = `JointTrajectoryConfig`, prior art ros2_control
  joint_trajectory_controller, moteus per-command kp/kd scale, bam_ws `fullarm_jtc` (per-frame `kp_scale` /
  `kd_scale`). WHY this box (Zach's rule, 2026-11-12: same input and output types = the same black box): it takes every
  `JointTrajectory` the box's rungs give it and must equal the JTC on all of them; the compliant type reduces to that
  input (`nominal()`), so it is a richer message into the same box, not a new box. A box of its own would hold one
  controller and no rung, and the "no contact, same tracking" question would have no ladder to answer it on. Every test
  parametrized over the box's built controllers runs it.

### 9.3 Five-bar contact on the bench (`bench/fivebar.py`, `bench/types.py`, `bench/plant.py` as needed)

- **Scene.** `FivebarPlant.reset` accepts `Scene(belt=True, belt_speed_m_s=0.0, contact_stiffness_n_m=K,
  contact_damping_n_s_m=B, extras={"contact": FivebarContact(...)})`:
  - `FivebarContact(belt_top_z_m, item=None, post=None)`: a horizontal belt plane whose top face is at world
    `belt_top_z_m`, not moving (a non-zero `belt_speed_m_s` raises `ValueError`: the touch ladder needs no moving belt);
  - `ContactItem(center_xy_m, size_xy_m, height_m)`: a rigid box standing on the belt, its top at `belt_top_z_m +
    height_m`, fixed to the world;
  - `ContactPost(center_xy_m, radius_m, top_z_m)`: a vertical cylinder fixed to the world from the belt top up to
    `top_z_m`;
  - `scene.belt=True` without `extras["contact"]` raises `ValueError`; pushes stay refused; `Scene()` (no belt) is the
    free plant of amendment 5, unchanged.
- **Arm geoms.** The bare model has none; the plant adds, on a private copy, contact geoms for the claw (welded shut),
  the claw's tip and the wrist links, sized from the bam_fb_v2 description's collision meshes (cite file and line). The
  tip is ONE sphere (`CLAW_TIP_RADIUS_M`, its lowest point the claw's lowest point when it points down) so a flat surface
  meets it at one point. Only arm-geom × scene-geom pairs collide (explicit `<pair>`s, `condim="1"`: frictionless, as
  amendment 1.5's belt); the arm never collides with itself and the free model gains no constraint.
  `FivebarPlant.tool_tip_below_site_m(q) -> float`: how far the tip sphere's lowest point is below the tool site at drive
  angles q (m).
- **Contact law in real units, calibrated and tested.** Every pair is calibrated as `arm.py`'s `ContactCalibration` does
  (MuJoCo's negative solref is acceleration units: `solref = (-K (1 - d) diag, -B (1 - d) diag)`, `diag` read from a
  probe contact of that pair, `solimp` d = 0.02), so one contact gives F = K·depth + B·depth rate. The item and the post
  use the scene's K and B too. `plant.contact_calibration` records what was used.
- **Readouts, every physics step** (`samples()`, and `EpisodeLog` gains the two optional fields, `None` on a log
  without them):
  - `contact_force` (N, 3): the total force the scene exerts on the arm, world frame (normal only: the pairs are
    frictionless); `in_contact`: any arm–scene contact with a positive normal force; a `touch` event at the first;
  - `contact_depth_m` (N,): the penetration of the contact carrying the largest normal force (0 without contact);
  - `gear_torque` (N, J): **τ_gear = τ_motor − armature·q̈**, per drive, with τ_motor the board's applied torque of that
    step (`tau`), armature the plant truth's (`FivebarTruth.armature_kg_m2`) and q̈ = (q̇ after the step − q̇ before it)
    / dt, the drive's true velocity. Friction sits on the link side of the gear in this split (conservative for a shock),
    as the archived `bam_impedance_controller` lane defined it (bam_ws `refs/archive/claude/bam-impedance-controller`,
    `sim/gearbox.py`, `sim/loop.py` docstring; its `tests/test_gearbox.py` is the 1-DoF check ported here). The pure
    function is `metrics.gear.gear_torque(motor_nm, armature_kg_m2, qd_before, qd_after, dt)`.
- **Free flight is unchanged.** With `Scene()` every recorded sample (t, q, qd, tau, tool_pos, contact_force,
  in_contact, at_cap) is what it was at `ccbdf3e`: a sha256 digest of a scripted open-loop 0.6 s episode was recorded
  before the build (`tests/test_acceptance_compliant_fivebar.py`); the existing five-bar tests and ledgers stand
  unmodified.

### 9.4 Gear ratings (`bench/fivebar.py`: `FIVEBAR_GEAR_RATINGS`, `metrics/gear.py`: `GearRating`)

`GearRating(rated_nm, momentary_nm, part, source)`, per drive:

| drives | part (robotparts) | rating used for the load ratio | momentary limit | source |
|---|---|---|---|---|
| j1, j2, c1 | StepperOnline AD60 10:1 (`stepperonline-ad60-g10-d14`) | 18.0 N·m (max permissible) | 80.0 N·m (momentary permissible) | `/home/bam/robotparts/parts/stepperonline-ad60-g10-d14/part.py:40` and `:45` |
| w1, w2, w3 | GIM4305-10 (`aifitlab-8541438771336`) | 1.05 N·m (rated, GDZ34 column) | 3.82 N·m (stall, GDZ34 column) | `/home/bam/robotparts/parts/aifitlab-8541438771336/part.py:59` and `:61` |

The wrist gearbox has no published repeated-peak rating, so its load ratio uses the rated torque (plan note). The AD60
states no rated (continuous) torque; its max permissible torque is the rating.

### 9.5 Metrics (`metrics/names.py`; new family `gear`; `metrics/touch.py`: `touch_metrics(log, *, ratings, stop_t=None)`)

Touch = the first plant sample with `in_contact`. F = |contact_force| (magnitude). Every value below is `None` ("not
measured") when its input is missing, never 0, and a gate on a `None` fails.

| name | unit | family | better | definition |
|---|---|---|---|---|
| `first_hit_peak_n` | N | contact | lower | max F over [touch, touch + 30 ms]. None without a touch. |
| `press_peak_n` | N | contact | lower | max F over (touch + 30 ms, touch + 0.5 s]. None without a touch or without a sample in that window. |
| `touch_speed_mm_s` | mm/s | contact | none | 1000 · |tool_pos[touch] − tool_pos[touch − 1]| / (t[touch] − t[touch − 1]) (3-D, the true tool). None without a touch or at sample 0. |
| `overtravel_mm` | mm | contact | lower | n = the unit vector opposite the contact force at the sample of the largest F in [touch, touch + 0.5 s] (into the obstacle); 1000 · max over host ticks with sent_t ≥ touch of (ref_tool_pos − tool_pos[touch]) · n, floored at 0: how far the reference ran past the point of touch. None without a touch or without ref_tool_pos. |
| `gear_load_ratio_max` | "" | gear | lower | max over drives of gear_peak / rated (§9.4). None without gear_torque. |
| `gear_momentary_ratio_max` | "" | gear | lower | max over drives of gear_peak / momentary. None without gear_torque. |
| `cap_hold_max_s` | s | health | lower | the longest unbroken run of plant samples with one drive at its cap (`at_cap`), × the physics dt, max over drives; 0.0 when no drive reached its cap. None without at_cap samples. |
| `force_release_s` | s | contact | lower | given the watch's stop time (§9.6), the first sample time t* ≥ stop after which F < 5 N on every later sample, minus stop. None without a stop (reaction "none", or the watch never tripped) or when F never stays under 5 N. |

Per drive (`PER_JOINT_METRICS`, keys `<name>.<joint>` in `touch_metrics`' dict): `gear_peak_nm` (N·m, gear, lower: max
|gear_torque| over the run) and `gear_load_ratio` ("", gear, lower: that ÷ the drive's rated torque).

WHY not reuse `contact_peak_n`: its definition is the same window, but it reads `contact_force[:, 2]`, the planar belt's
normal (the planar plant adds friction along x). The touch ladder strikes a post sideways, whose normal is horizontal;
`first_hit_peak_n` reads the magnitude. On a belt or item touch (frictionless pairs, force along +z) the two are equal.
`episode_metrics` returns the new names too (None where the log cannot give them).

### 9.6 The touch ladder (`bench/touch.py`, CLI `robot-controllers touch`, ledger `results/touch/results.json`), frozen before it runs

> Round 2 (§9.11, 2026-12-02) supersedes this section's controllers, poses, reactions, enumeration and ledger shape;
> the descent, band, transfer, IK, scenes' contact law, host and bus below stand unless §9.11 says otherwise.

**Poses** (`TOUCH_POSES = ("P1", "P2", "P3")`, `touch_pose(name) -> TouchPose`). Let p_s and R_s be the tool site's world
position and rotation at `STATION_HOME_Q`, and φ_s = atan2(p_s.y, p_s.x). Pose (r, Δφ, z) has its grasp point
G = (r cos(φ_s + Δφ), r sin(φ_s + Δφ), z) and orientation R = Rz(Δφ)·R_s:

| pose | r (m) | Δφ | z (m) |
|---|---|---|---|
| P1 | 0.30 | 0° | −0.56 |
| P2 | 0.40 | +15° | −0.56 |
| P3 | 0.35 | −15° | −0.60 |

(Checked reachable within the joint ranges, vertical line 60 mm above to 10 mm below and the 100 mm transfer, on
`ccbdf3e`'s model by the ruler author.) `TouchPose` carries `name`, `grasp_position_m` (G), `rotation` (R),
`grasp_q`, `hover_q` (G + 50 mm in z) and `surface_z_m` = G.z − `tool_tip_below_site_m(grasp_q)`: the planned surface
is where the tip touches when the tool site is at G.

**IK.** Every joint vector of a touch trajectory solves the tool site's pose (position and R) by damped Gauss-Newton on
the 6×6 pose Jacobian (finite differences of the closed-chain forward kinematics, central, 1e-7 rad), λ² = 1e-6, steps
clipped to 0.05 rad, seeded by the previous sample's solution (the first by `STATION_HOME_Q`), converged to 1e-10
(position m + rotation rad). Velocities: q̇ = J(q)⁻¹·(ṗ, 0); accelerations `np.gradient(q̇, t, edge_order=2)`; effort =
`fivebar_feedforward("rigid_body")(q, q̇, q̈)`. Samples every 4 ms, end included, as `rungs.sample_tool_path`
(`t[-1]` = the total); segments use `rungs.quintic` along the line, as `rungs.belt_segments` does.

**The descent** (scenes free, belt, item_early; the same nominal for all three controllers and all three scenes at a
pose and speed v): with S = G (the tool site when the tip is at the planned surface): hold 0.2 s at S + 50 mm·ẑ
(hover); blend from rest to v over the 25 mm down to the **band top** S + 25 mm·ẑ (duration 2·0.025/v); cruise at v
down to S (0.025/v); blend from v to rest over 10 mm to S − 10 mm·ẑ (2·0.010/v, aiming 10 mm below the surface as R3);
hold 0.5 s. t_B = 0.2 + 2·0.025/v is when the reference crosses the band top.

**The touch band**: from the band top (planned surface + 25 mm: the item excess 20 mm + the camera's budgeted top
error 5 mm, `first_grasp.CAMERA_BUDGET_MM`) down to the end of the trajectory.

**The transfer** (scene post): from the hover point H = S + 50 mm·ẑ, a horizontal straight line of 100 mm toward the
base axis (u = −(H.x, H.y)/|(H.x, H.y)|), orientation R: hold 0.2 s; blend 0 → 340 mm/s over 30 mm; cruise 40 mm; blend
to rest over 30 mm; hold 0.5 s. The post (radius 15 mm, top 300 mm above the belt) stands on that line, placed so that
its surface first meets the arm's contact geoms when the reference tool site is 50 mm along the line (mid-cruise),
computed from the geoms at R.

**The joints that move the tool in z** (`z_joints(pose)`): at `grasp_q`, the drives j with |∂z_site/∂q_j| ≥ 0.25 ·
max_j |∂z_site/∂q_j| (central differences of `fivebar.tool_position`, 1e-6 rad), in `FIVEBAR_JOINTS` order. One set per
pose, for its whole trajectory.

**The controllers** (`TOUCH_CONTROLLERS`), with kp, kd, cap = `fivebar_board_config()` (the deployed gains and caps),
f(t) = 1 for t ≤ t_B − 0.06 s, linear from 1 to 0.3 over [t_B − 0.06, t_B] (three 50 Hz ticks), 0.3 after:

- `jtc_deployed` (a): `joint_trajectory_controller` on the plain nominal (`touch_trajectory` returns a `JointTrajectory`).
- `soft_z` (b): `compliant_trajectory_controller` on a `CompliantJointTrajectory`: for j ∈ z_joints, stiffness =
  kp_j·f(t), damping = kd_j·√f(t) (the joint's damping ratio kept); every other joint NaN in both; no max_effort column.
- `soft_z_capped` (c): (b) plus a max_effort column: for j ∈ z_joints, cap_j + λ(t)·(b_j(t) − cap_j) with λ = (1 − f)/0.7
  and b_j(t) = min(cap_j, |g_j(q(t))| + 0.25·cap_j), g = `fivebar_feedforward("gravity")` at the sample's reference q
  (gravity plus a margin of a quarter of the cap); every other joint NaN.
- Each column is evaluated on the trajectory's own samples. In the post scene there is no band: (b) and (c) carry f = 1
  (and the full caps) throughout, so they differ from (a) only in sending the deployed values explicitly. WHY kept: the
  strike is the case the band does not cover, and G4 asks whether the watch alone protects the gears there.
- Every controller runs with `JointTrajectoryConfig()` (no path tolerance, no config cap).

**Host and bus**: `HostTiming(rate_hz=50, command_delay_s=0.0055, reply_delay_s=0.0015, include_compute=False)` (the
twin's bus, amendment 5.8; compute off the send time so a rerun gives the same numbers); seed 0. Episode duration = the
trajectory's + 0.5 s. Plant: `FivebarPlant()` (truth and deployed boards).

**Scenes** (`TOUCH_SCENES`, `touch_scene(episode) -> Scene`), with K = stiffness × 1000 N/m and the contact damping B =
2·0.3·√(K·1.6 kg) (a contact damping ratio of 0.3 on the plan note's median 1.6 kg behind the tip):
`free` = `Scene()` (no contact); `belt` = the belt at `surface_z_m`; `item_early` = that belt plus a 60 × 60 mm item
centred under G, 20 mm tall (its top 20 mm above the planned surface); `post` = the belt plus the post, K fixed at
100 N/mm.

**Reactions** (`REACTIONS`): `none` (the reference runs to its planned end: the worst case) and `watch`, the real pick
code's contact watch (bam_ws-armhold `first_grasp.py:331-345`, `DESCENT_HEAD_REAL_STOP_S` 0.145 + one 20 ms tick):
- residual at a host tick, per drive = |tau − tau_ff| of the plant sample the host read that tick (the board's applied
  torque less the feed-forward it was adding);
- `ContactWatch(thresholds_nm={"j2": 2.5, "c1": 2.5, "w1": 0.3, "w2": 0.3, "w3": 0.3}, hold_s=0.060,
  arm_after_s=0.2)`, `update(wake_t, residual) -> trip time | None`: armed from wake 0.2 s (after the first hold); it
  trips on the first tick at which some watched drive has been over its threshold on every tick since a tick t0 with
  wake − t0 ≥ 0.060 s (1e-9 allowance): at 50 Hz the fourth tick in a row. It trips once;
- the stop: on the first host tick with wake ≥ trip + 0.165 s the runner replaces the input with a one-sample hold at
  the controller's `predicted_state(clock_s).position` (velocity 0, effort = the gravity feed-forward there; for (b) and
  (c) a `CompliantJointTrajectory` carrying the columns sampled at that clock). Events `watch_trip` and `watch_stop`
  (`"t"` = that tick's wake) go in the log; `stop_t` for `force_release_s` is the `watch_stop` time.

**The enumeration** (`episodes()`; `TouchEpisode(controller, scene, speed_mm_s, stiffness_n_mm, pose, reaction)`, its
`key` = `f"{controller}|{scene}|{speed:g}mm/s|{'-' or f'{stiffness:g}N/mm'}|{pose}|{reaction}"`), nested loops in this
order: scene (`TOUCH_SCENES`) → pose → speed → stiffness → reaction → controller:

| scene | speeds (mm/s) | contact stiffness (N/mm) | reactions | episodes |
|---|---|---|---|---|
| free | 10, 20, 50, 100, 200, 340 | — (None) | none | 3 × 6 × 3 = 54 |
| belt | 10, 20, 50, 100, 200, 340 | 2.7, 20, 100 | none, watch | 3 × 6 × 3 × 3 × 2 = 324 |
| item_early | 10, 20, 50, 100, 200, 340 | 2.7, 20, 100 | none, watch | 324 |
| post | 340 (session speed) | 100 | none, watch | 3 × 3 × 2 = 18 |

720 episodes. The belt stiffnesses are today's touch-off readings (2.7 and 20.5 N/mm, Dec 2) and the earlier studies'
assumption (100 N/mm).

### 9.7 Gates (provisional: the plan note's defaults, Zach's to change; `touch_gates(row, *, jtc_free_row=None)`)

> Round 2 (§9.11.2, §9.11.8) adds G1b and G2b, judges G3 and G4 under `watch_lift`, and replaces the headline.

| gate | rows | metric | op | value |
|---|---|---|---|---|
| G1 free space | free | `tool_p95_mm` | ≤ | 1.10 × the `jtc_deployed` row's at the same pose and speed (no JTC row, or its value None → not passed) |
| G2 planned touch | belt | `first_hit_peak_n` | ≤ | 30 |
| | | `gear_load_ratio_max` | ≤ | 0.6 |
| G3 item 20 mm early | item_early | `press_peak_n` | ≤ | 30 |
| | | `gear_load_ratio_max` | ≤ | 1.0 |
| | | `cap_hold_max_s` | ≤ | 0.1 |
| G4 post at session speed | post, reaction `watch` | `gear_momentary_ratio_max` | ≤ | 1.0 (every gear peak under its momentary rating; the wrist's under stall) |
| | | `force_release_s` | ≤ | 0.2 |

`touch_gates` returns the row's `GateResult`s as a tuple (`bench.types.judge`, so a None is "not measured" and fails); a post row
under reaction `none` has none (reported, not gated). **The headline** (`safe_touch_speeds(rows)`, a key
`f"{controller}|{stiffness:g}|{reaction}"` for every controller × belt stiffness × reaction): the highest listed speed s
such that, at s and at every lower listed speed, every pose's `belt` row passes all of G2 and its `item_early` row
passes all of G3; None when even 10 mm/s fails. WHY "and every lower": a safe speed that a slower touch fails is not
safe. Exact parity (9.2) is the other half of G1.

### 9.8 Outputs the builder produces

> Round 2 (§9.11.7) moves the per-row traces out of the git ledger into a sidecar and changes the schema to `touch-2`.

- **Ledger** `results/touch/results.json`, schema `robot-controllers/touch-1`, by the ledger rules of §5 (generated
  block with commit, dirty, robot_msgs version and sha, plant, host, python, mujoco, date): `definition` (everything in
  9.6 and 9.7 as data: poses, z_joints per pose, speeds, stiffnesses, scenes, reactions, the band, the ramp, the cap
  margin, the watch, the ratings with sources, the gates), `rows` (one per episode in `episodes()` order: the episode's
  fields and `key`, `metrics` = `touch_metrics` + `tool_p95_mm` + `tracking_p95_deg`, `gates` (`gate_rows`), `passed`,
  `events`, `trace`), `summary` (`safe_touch_speed`, G1 per controller, G4 per controller), `outputs` (`report_html`,
  `hero_video`: absolute paths). Trace per row at 1 kHz: `t`, `tool_force_n`, `tool_z_err_mm` (tool z − reference
  tool z), `gear_ratio.<joint>` (gear torque ÷ rated, signed) for the six drives; floats to 4 significant digits.
- **Report**: a self-contained HTML built by `docs/build_touch_report.py` into the main checkout's
  `reports/touch-ladder-<date>.html` (media in `reports/media/`): per scene, the three controllers side by side as time
  series on one shared time axis (aligned at touch) and shared scales: tool contact force, each drive's gear torque as
  a fraction of its rating, tool z error; the safe-touch-speed table; G1 and G4 tables; a short muted looping hero video
  (MP4 + GIF fallback) of one touch (belt, 20 N/mm, 100 mm/s, P1, reaction none) with the three controllers side by
  side, rendered from the actual sim runs (MuJoCo offscreen), never a drawn animation.
- Run once and commit the ledger. Sequential by default; `--workers` at most 2, `taskset -c 2-5,16,17` (amendment 5.10's
  arm-powered rule binds).

### 9.9 Write set and acceptance

The builder writes `controllers/compliant_trajectory.py`, `registry.py` (one entry), `bench/fivebar.py`, `bench/types.py`
(the two `EpisodeLog` fields), `bench/plant.py` and `bench/loop.py` as needed (a `CompliantJointTrajectory` script
message: the reference is its `nominal()`), `bench/touch.py`, `bench/cli.py`, `metrics/names.py`, `metrics/gear.py`,
`metrics/touch.py`, `metrics/episode.py`, `docs/build_touch_report.py`, `results/touch/`, its own tests, and robot_msgs'
`CompliantJointTrajectory` on its branch (§9.1). **`tests/test_acceptance_compliant_*.py` are the ruler's, committed
before the build and read-only to the builder** (a test it cannot pass is reported FAIL, with the reason). Landing needs
robot_msgs' type on its `main` first (a version bump to 0.19.0 there) and this package's `robot-msgs>=0.19.0`; the path
source already points at `../robot_msgs`.

### 9.10 Open questions for the dispatcher (written with the ruler; none blocks the build)

1. **Lookahead and velocity mode.** The brief says the law is the JTC's "same sampler, lookahead, velocity mode";
   the JTC has neither (they are `LayoutController`'s). The contract takes the JTC as it is. The real arm's
   `fullarm_jtc` samples 5.5 ms ahead; a compliant `LayoutController` (columns through `board_scheduled`) is the later
   step if the study wants the deployed lookahead.
2. **Gear rating of the wrist.** The GIM4305-10 page has two driver columns (GDZ34: 1.05 / 3.82 N·m; GDS34: 1.0 /
   3.47 N·m). The table uses GDZ34 as robotparts records it; which driver the arm runs is not in robotparts.
3. **The watch's residual.** Defined here as |applied − feed-forward| on the board sample the host read. The real
   `ContactWatch` in bam_ws-armhold was not read line by line for this ruler (only its constants and the stop time); if
   its residual differs (e.g. against a model torque, or filtered), the study's `watch` row should follow it.
4. **The stop is a step.** The real arm's 0.145 s includes decelerating; here the reference freezes at trip + 0.165 s.
   This is the earliest the real arm's reference stops, so it understates the real overtravel by the deceleration
   distance (at most ~v·0.1 s / 2).
5. **The post scene has no band.** (b) and (c) equal (a) there except for sending the deployed gains explicitly.
   If Zach wants the transfer softened too, that is a fourth controller, not a change to these three.
6. **Mass behind the tip for the contact damping** is the plan note's median (1.6 kg), not computed per pose.


### 9.11 Amendment 9, round 2 (2026-12-02: five controllers, a reach gate, the real watch with its lift, real poses, the lookahead, a trajectory-speed sweep; additive; ruler written before the round-2 build)

Round 1 (§9.6-§9.8, ruler `20b2df3`, build `c7a6d5f`, ledger `07e6a41`, four acceptance tests corrected in the round-2
ruler's part A) stays as history; this section supersedes what it names and nothing else. Zach, 2026-12-02, on this
controller's gate 2: *"make sure that we also are able to do like our speed sweeps on it and it tracks with low error"*,
*"from 0.1 to 1"*.

What round 1 found (ledger `07e6a41`, sim only): the JTC at deployed gains with the watch passes every gate up to 50
mm/s; at 100 mm/s an item 20 mm early pins the wrist pitch drive w1 at its cap; soft z (×0.3) keeps w1 at its resting
load on the early item at every speed but stalls above the belt in 21 of 54 belt rows (free rows: the tool rests 7-11
mm above its planned end against the JTC's 0.6-4 mm) and worsens free-space tool error; `soft_z_capped` had
`soft_z`'s verdict on all 240 of its rows (its banded cap, gravity + a quarter of the deployed cap, hardly bound); G4 could not
pass because the round-1 stop freezes the reference and never lifts.

`bench.touch.STUDY_ROUND = 2` marks a round-2 build (round-1 acceptance tests that pin round-1 constants skip on it and
name their round-2 replacement); `SCHEMA = "robot-controllers/touch-2"`.

#### 9.11.1 The controllers (`TOUCH_CONTROLLERS`, in this order)

`("jtc_deployed", "soft_z_05", "soft_z_07", "cap_only", "soft_z_03")`. kp, kd, cap = `fivebar_board_config()`; the
ramp, the band and `z_joints` are round 1's (§9.6); f_s(t) = 1 for t ≤ t_B − 0.06 s, linear from 1 to s over [t_B −
0.06, t_B], s after; λ(t) = 0 for t ≤ t_B − 0.06, linear 0 → 1 over the same 60 ms, 1 after. Every column is evaluated
on the trajectory's own samples; a joint a controller does not name is NaN in every column it carries.
In the post scene there is no band, as round 1: f_s = 1 and λ = 0 throughout (the columns carry the deployed
values).

| controller | message | columns |
|---|---|---|
| `jtc_deployed` | the plain nominal (`JointTrajectory`) | none |
| `soft_z_05`, `soft_z_07` | `CompliantJointTrajectory` | j ∈ z_joints: stiffness kp_j·f_s, damping kd_j·√f_s, s = 0.5 / 0.7; no max_effort column |
| `cap_only` | `CompliantJointTrajectory` | **no stiffness or damping column** (the deployed gains, untouched); max_effort for j ∈ `cap_only_joints(pose)` = z_joints ∪ {w1} (`FIVEBAR_JOINTS` order): cap_j + λ·(b_j − cap_j), b_j(t) = min(cap_j, \|g_j(q(t))\| + m_j), g = `fivebar_feedforward("gravity")` at the sample's reference q |
| `soft_z_03` | as `soft_z_05` with s = 0.3 | round 1's `soft_z`, exactly (the continuity reference) |

`SOFT_FACTORS = {"soft_z_03": 0.3, "soft_z_05": 0.5, "soft_z_07": 0.7}`. **The cap margin** `CAP_ONLY_MARGIN_NM`:
m = 4.0 N·m for j1, j2, c1 and 0.45 N·m for w1 (w2, w3 0.45 should the lever rule ever name them). Justified from the
round-1 ledger (`07e6a41`, `jtc_deployed`, free rows, reaction none, the trace window from 50 ms before the planned
touch to 0.5 s after it, |gear torque − its resting value at the window's end|): the largest departure from the resting
load a free descent needed at ≤ 100 mm/s was 0.79 N·m on j1, 0.52 on j2, 0.28 on c1 and 0.10 on w1 (at 200 mm/s 1.0 /
2.1 / 0.74 / 0.27; at 340 mm/s 1.9 / 6.6 / 2.0 / 0.52). m is ≥ 5× those at ≤ 100 mm/s, so the cap does not bind on a
free descent there and a planned belt touch still reaches the surface (the stiffness, which set round 1's stall, is the
deployed one); and m is 1.5-1.6× the watch's margins (2.5, 0.3 N·m, §9.11.3), so a press can still exceed the watch's
margin before the cap clips it (a cap at gravity + the watch margin would hold the residual at the margin and the watch
would never trip). On w1 the banded cap is ≈ 0.46 + 0.45 = 0.91 N·m (deployed 1.0174; rated 1.05): the drive round 1
pinned. At 340 mm/s the cap can bind on j2 and w1 during the descent's last 25 mm: a finding, reported.
`soft_z_capped` is dropped: round 1 gave it `soft_z`'s verdict on all 240 of its rows (its band cap, gravity +
0.25·cap, sat above what the soft gains asked for).
**Where `soft_z_03` runs:** the `free` and `belt` scenes, reaction `none` only (the two scenes that showed round 1's
stall); nowhere else.

#### 9.11.2 Reach: `reach_error_mm`, `belt_gap_mm`, gates G1b and G2b

Pure functions in `metrics/touch.py`, metrics in `metrics/names.py` (family `contact`, better `lower`):

- `reach_error_mm(t, tool_z_m, *, planned_z_m, end_s) -> float | None` = 1000 · (z̄ − planned_z_m), z̄ = the mean of
  `tool_z_m` over the samples with end_s − 0.1 ≤ t ≤ end_s; signed (positive: resting above the plan); None with no sample in that
  window. In a touch row (scene `free` only; None in every other scene): `tool_z_m` = the true tool site's z
  (`EpisodeLog.tool_pos[:, 2]`), `planned_z_m` = the nominal's final tool z (G.z − 0.010), `end_s` = the nominal's last
  time (the end of its 0.5 s end hold).
- `belt_gap_mm(t, tip_z_m, *, surface_z_m, start_s, end_s) -> float | None` = 1000 · (min over start_s ≤ t ≤ end_s of
  `tip_z_m` − surface_z_m); None with no sample there. In a touch row (scene `belt` only): tip_z = tool site z −
  `tool_tip_below_site_m(q)` per plant sample, `surface_z_m` = the pose's, `start_s` = t_B (the band top), `end_s` = the
  nominal's last time. ≤ 0 means the tip reached the belt; a row that never touched has a positive gap.

Gates (`touch_gates`):

| gate | rows | metric | op | value |
|---|---|---|---|---|
| G1b reach | free | `reach_error_mm` | ≤ | the `jtc_deployed` row's `reach_error_mm` at the same pose and speed + 2.0 (no JTC row or its value None → not passed, "not measured") |
| G2b reached the belt | belt (every reaction) | `belt_gap_mm` | ≤ | 0.0 |

WHY relative to the JTC, not the brief's absolute 2.0 mm: the deployed JTC itself rests 3.3-3.8 mm above its planned
end on the free scene (measured by the ruler author on the round-1 build, P1, 10 and 100 mm/s; round 1's ledger shows
the same at the planned surface: 0.6-4.0 mm), so an absolute 2.0 fails every controller and the headline would be
None everywhere. The intended reading, "a controller that cannot reach the grasp height fails for that named reason",
is that it rests more than 2 mm higher than the deployed controller does. Round 1's soft z rests 6-7 mm higher (fails);
G1b names the reason ("G1b: rests N mm above the plan, the deployed JTC M mm"). A belt row that never touches fails G2b
with its measured gap (and G2's `first_hit_peak_n` as "not measured"): never "not measured" alone.

Every touch row also carries `touched` (bool: a sample with `in_contact`) and per-drive `cap_hold_s.<joint>` (the
longest unbroken at-cap run of that drive, s; `cap_hold_max_s` is their max).

#### 9.11.3 The watch as the real code runs it, and `watch_lift`

Read line by line in bam_ws-armhold `src/dev/bam_rack_twin/bam_rack_twin/hardware/first_grasp.py` (`ContactWatch`
5236-5372, `watched_loop` 5375-5399, `run_watched` 5460-5487, `back_out` 6623-6683, `_rise_line` 6441-6460, the
contact trip 7361-7370, constants 245-246, 432-437, 455-459). **Open question 3 is answered: the real residual differs
from round 1's** in four ways, and round 2 follows the real one:

- **residual** at host tick k, per watched drive (j2, c1, w1, w2, w3; j1 is not watched) = the board's measured torque
  in the sample the host read that tick (`tau` at the row `searchsorted(log.t, state_stamp − 1e-12)`) **minus the
  feed-forward the host sent on the previous tick** (`cmd_feedforward[k − 1]`: "the torque answers the command before
  it", `observe` 5321-5328, the wrist's `wrist_torque_less_ff` the same), **less a baseline**: the per-drive median of
  the first `CONTACT_BASELINE_TICKS` = 10 residuals of the move (ticks 1-10; tick 0 has no previous command and is not
  observed), which are never judged;
- **margins** `CONTACT_MARGIN_FIVEBAR_NM` 2.5 (j2, c1), `CONTACT_MARGIN_WRIST_NM` 0.3 (w1-w3), on |residual|;
- **judged only while the reference moves**: tick k is judged iff its trajectory time s_k (wake − the input's start)
  is ≤ the nominal's end and |ż_ref(s_k)| ≥ `JUDGE_SPEED_FRACTION` 0.25 × max |ż_ref| over the nominal, ż_ref the
  vertical speed of the nominal's tool path (`np.gradient` of `tool_position(nominal.positions)[:, 2]` on its 4 ms grid,
  linear between samples); a path whose max |ż_ref| is under 1 mm/s (the post's horizontal transfer) has every tick up
  to its end judged. `watch_judged(nominal, s) -> bool` in `bench/touch.py`. (The real code's `--descent-guard` / envelope modes judge from a start sample instead; round 2 runs
  the default, as the guard-off pick would.) A tick not judged resets the count;
- **debounce** `CONTACT_DEBOUNCE_TICKS` = 3: it trips on the **third** judged tick in a row with some watched drive over
  its margin (round 1 tripped on the fourth). It trips once.

`RealContactWatch(margins_nm=WATCH_MARGINS_NM, baseline_ticks=10, debounce=3)` in `bench/touch.py`, `observe(wake_t,
residual_nm: Mapping[str, float], judged: bool) -> dict | None` (the trip record `{"t", "joints", "residual_nm"}` on the
tick it trips, else None; residual_nm raw, the watch subtracts its baseline). `WATCH_MARGINS_NM = {"j2": 2.5, "c1": 2.5,
"w1": 0.3, "w2": 0.3, "w3": 0.3}`.

**Reaction `watch_lift`** (`REACTIONS = ("none", "watch_lift")`; round 1's `watch`, the freeze, stays runnable as the
reference and is not enumerated). On the trip tick: event `watch_trip` (`"t"` = its wake, `"joints"`, `"residual_nm"`).
On the next host tick (the first wake after the trip; the real tape ends at the trip and `back_out` holds where the arm
is) the runner replaces the input with ONE plain `JointTrajectory` starting at that wake (event `watch_stop`, `"t"` =
that wake = `stop_t`):

1. **hold** `BACK_OUT_HOLD_S` = 0.2 s at q_m, the measured position of the state the host read that tick (velocity 0,
   effort = the gravity feed-forward at q_m);
2. **lift** `CONTACT_LIFT_M` = 0.030 m straight up (world +z) from the tool site at q_m, orientation kept (the site's
   rotation at q_m), one `rungs.quintic` rest-to-rest segment of duration 1.875 · 0.030 / 0.010 = 5.625 s (peak 10 mm/s
   = `SLOW_SPEED_M_S`, the real rise's speed), samples every 4 ms with the end, joints by §9.6's IK seeded at q_m,
   velocities, accelerations and the rigid-body effort as §9.6; event `watch_lift` at the lift's start;
3. then the last sample held.

WHY a plain `JointTrajectory` (deployed gains, no column): the real back-out runs `mover.run` at the session's gains;
for a compliant controller the plain input clears the columns (§9.2). WHY 30 mm and not on to the cleared height (50
mm over the grasp, `CLEARED_ABOVE_GRASP_M`): 30 mm is the real minimum and takes the tip clear of a 20 mm item; the rest
of the real rise is free flight. Under `watch_lift` the episode's duration is the nominal's + 0.5 s + `BACK_OUT_S` =
0.2 + 5.625 + 0.3 = 6.125 s (a row that never trips just holds). `force_release_s` reads `stop_t` = the `watch_stop`
time. **G3 (all three) and G4 (both) are judged on `watch_lift` rows; G2 and G2b on belt rows of every reaction.**

#### 9.11.4 Real grasp poses (`TOUCH_POSES = ("R1", "R2", "R3")`, `REAL_POSES`)

From real five-bar pick runs (read only), all `first_grasp.json` outcome "success", grasped, claw mount yaw 0, folders
`/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real/pick_loop_full_arm_repick_real_<run>`; grasp = the last row
of the `grasp_stop.hold` move after the descent (the settled arm before the close), hover = the first sample of the
`hover->grasp (slow)` move (the descent's start, planned 50 mm above). Bench order (j1, j2, c1, w1, w2, w3), rad:
j1 = `timeline.npz` J1, j2 = Craig J2 − 90°, c1 = Craig C1 − 137.45861811322055° (bam_cad_descriptions
`descriptions/bam_fb_v2.py:25`; the rule of bam_ws `fullarm_jtc.py:102-107`), w = the wrist boards through the homed
map of 2026-12-01T20:09:05Z (sign·(board − zero) + joint_at_zero); measured within 5.5 mrad of each run's own plan.

| pose | run (UTC) | cycle, item | grasp_q (rad) | real hover_q (rad) | tool site at grasp (m) |
|---|---|---|---|---|---|
| R1 | 175245 (2026-12-02 17:52Z), t 1074.3427 s | 2, clear_vial (far) | −0.030227, 0.475703, 1.202392, 0.620805, 1.688105, −1.268244 | −0.033870, 0.628046, 1.170274, 0.478816, 1.689351, −1.268628 | (−0.2904, −0.0827, −0.5605) |
| R2 | 214256 (2026-12-01 21:42Z), t 104.5624 s | 1, clear_vial (near) | −0.274417, 0.677421, 2.227378, 1.518951, 1.523969, −2.869624 | −0.303850, 0.937814, 2.138024, 1.380413, 1.552251, −2.870583 | (−0.0823, 0.0554, −0.5718) |
| R3 | 034959 (2026-12-02 03:49Z), t 294.5693 s | 4, blue_cap (mid) | −0.220057, 0.508683, 2.075131, 1.894488, 1.642948, 2.029239 | −0.244025, 0.798222, 1.973313, 1.718943, 1.663081, 2.034704 | (−0.1452, −0.0003, −0.5698) |

`touch_pose("R<n>")`: `grasp_q` = the table's exactly; G = the tool site at it; R = the site's rotation at it;
`hover_q` = §9.6's IK at G + 50 mm·ẑ with R seeded by `grasp_q` (so the descent stays the vertical line §9.6 defines;
the real hover is recorded as `real_hover_q` and lies within 3 mm of it: measured 1.8, 1.4, 2.2 mm); `surface_z_m` =
G.z − `tool_tip_below_site_m(grasp_q)` as §9.6 (the planned touch at the grasp: comparable with round 1; the run's own
measured belt sat 7.6-9.7 mm under the bench tip at the grasp and is recorded per pose as `real_belt_z_m`: −0.67502,
−0.68539, −0.68281 m, R1's raised 4.46 mm by its `--belt-residual-raise`). `REAL_POSES[name]` carries `run`, `folder`,
`cycle`, `item`, `grasp_t_s`, `hover_t_s`, `grasp_q`, `real_hover_q`, `real_belt_z_m`. Checked by the ruler author on
the round-1 build: every q within the model's joint ranges; the descent from 60 mm above to 10 mm below and the post
transfer converge; z_joints R1 (j2, c1), R2 and R3 (j1, j2, c1, w1). R2 and R3 are from the overnight runs before
Dec 2 local (the one Dec 2 daytime run that grasped is R1), on the same homing and calibration. The synthetic P1-P3
stay defined (`touch_pose("P1")` as §9.6) for round 1's tests and are not enumerated.

#### 9.11.5 The lookahead: columns through `LayoutController` (rung 1b)

- `LayoutController` (amendment 3) accepts a `CompliantJointTrajectory` wherever it takes a `JointTrajectory` (build,
  `replace_input`); it plays `nominal()` exactly as it plays a plain trajectory.
- **Parity (exact):** for any `LayoutConfig`, a `CompliantJointTrajectory.plain(trajectory)` input gives a ServoCommand
  equal field for field (NaN = NaN, None only = None) to the plain trajectory's, tick for tick, through `replace_input`
  and the end hold, and the same `status` and `clock_s`.
- **Columns** at each tick, sampled `gains_at(s_j, extrapolate="clamp")` per joint at that joint's own sample time s_j
  = clock + lookahead_j (the time its position is sampled at; one call per distinct lookahead):
  - `feedback_at == "board"`: stiffness, damping = the column's cell (NaN = that board's default), an absent column
    as without columns (`None`);
  - `feedback_at == "board_scheduled"`: a numeric cell replaces the schedule's gain for that joint; a NaN cell keeps
    the schedule's;
  - `host` and `split`: an input carrying a stiffness or damping column is refused with `ValueError` at build /
    `replace_input` (nothing changes); a max_effort-only input is taken;
  - max_effort: §9.2's rule against `config.max_effort_nm` (`min`; NaN on either side takes the other), any placement;
  - after the end: the last sample's columns; the secant's extra sample never changes the columns.
- **The touch ladder with lookahead.** `TouchEpisode` gains `lookahead: str = "calibrated"` (`"none"` reproduces round
  1: `joint_trajectory_controller` / `compliant_trajectory_controller`); `key` is round 1's, with `|la=none` appended
  when lookahead is `"none"`. `touch_controller_spec(episode) -> ControllerSpec`: for `"calibrated"`, for every
  controller, `layout_spec("trajectory", "trajectory", "board_gains", "board", touch_lookahead_s(), "secant_mid_ff",
  arm="bam_fivebar")` (the run sets `control_period_s` from the 50 Hz rung, as every bench run does).
  `touch_lookahead_s()` = `population.scenario_calibration("bam_fivebar", TOUCH_BUS, 50.0)["lookahead_s"]`, `TOUCH_BUS`
  = `BusTiming(command_delay_s=0.0055, reply_delay_s=0.0015, jitter_s=0.0, source="twin")` (the ladder's bus): the
  friction-aware bus delay every "calibrated" population config reads (§5.5), measured by the ruler author as
  `TOUCH_LOOKAHEAD_MS = (5.75, 12.5, 12.75, 5.25, 5.5, 5.5)`; the builder freezes those and a test asserts the
  calibration still returns them. WHY this layout: it is the population's board-PD family with the calibrated lookahead
  and the secant (P4s); P4s's plan-time model is replaced by the trajectory's own rigid-body effort column, which is
  what the touch nominal carries and what the JTC plays, so `jtc_deployed` with and without the lookahead differ only
  in the lookahead and the secant. The recommendation for `rigid_body` at 50 Hz is P7 (computed-torque gains re-sent
  each tick); its gains would overwrite a stiffness column every tick, so the board-gains layout is the one the
  columns mean something on (open question R2-2). **Every round-2 touch and sweep episode runs `"calibrated"`.**

#### 9.11.6 The trajectory-speed sweep (gate 2 for this controller)

The three-gates lane's tapes are not usable yet: `/archive/datasets/three_gates/pick_leg_tracking_1202/` holds
per-leg statistics (`part1_real_legs.json`, no command arrays) and an unfinished twin sweep (its Part 3: memory-killed;
25/50/75 % never ran, 100 % tripped wrist guards on 6 of 7 legs). Its baseline, cited: REAL TCP RMS median 4.46 mm,
end 1.49 mm, 129 legs, the legs flying at 2-6 % of rated. So the sweep runs on the bench's own legs, and **the
three-gates tapes replace them when they land** (same fractions, same gates).

- **Legs** (`SWEEP_LEGS = ("path", "R1-R2", "R2-R3", "R3-R1")`, `sweep_leg(name) -> JointTrajectory`, the base,
  unscaled): `path` = the trajectory `bam_fivebar/path@nominal` plays (`fivebar_targets()`, its input script at the
  rung's start q); `Ra-Rb` = a rest-to-rest `rungs.quintic` per joint from `touch_pose(Ra).hover_q` to
  `touch_pose(Rb).hover_q`, 1.0 s, samples every 4 ms with the end, velocities and accelerations analytic, the rigid-body
  effort.
- **Speed** (`SWEEP_FRACTIONS = (0.25, 0.50, 0.75, 1.00)` of rated): `RATED_SPEED_RAD_S` = bam_ws-armhold
  `speed_envelope.py:58` `RATED_VELOCITY_RAD_S` (j1, j2, c1 33.5103 rad/s = 1920°/s; w1-w3 33.0914 = 1896°/s: the
  three-gates lane's definition). A leg at fraction p is the base time-scaled by one factor for all joints (the path
  kept), k = max_j (max |q̇_j| / (p · rated_j)): t × k, q̇ / k, q̈ / k², the effort refilled by the nominal rigid-body
  model (`targets.TimeScaledScript`'s rule), so its binding joint peaks at exactly p × rated and every other joint
  lower. `sweep_trajectory(leg, fraction)`. At 75-100 % a leg lasts a few 50 Hz ticks (the three-gates lane hit the
  same); the gates below are relative, so they stay checkable; absolute error there is reported, not gated.
- **Runs** (`SWEEP_RUNS = ("jtc_deployed", "plain", "soft_z_05", "soft_z_07", "cap_only")`): every run the §9.11.5
  layout with the calibrated lookahead, free scene, `TOUCH_TIMING`, seed 0, duration the leg's + 0.5 s. `jtc_deployed`
  = the plain leg; `plain` = `CompliantJointTrajectory.plain(leg)`; the other three = the leg with that controller's
  columns over **a touch band at the leg's end**: t_B = the first sample time after which the reference tool site
  stays within 25 mm (3-D) of the leg's final tool position, the ramp before it as §9.11.1, the z-joints by §9.6's
  lever rule at the leg's final q (`z_joints_at(q)`), `cap_only` adding w1.
- `SweepEpisode(leg, fraction, run)`, `key` = `f"{leg}|{100 * fraction:g}%|{run}"`; `sweep_episodes()` in the order
  leg → fraction → run: 4 × 4 × 5 = **80**. `sweep_band_s(leg, fraction) -> float` (t_B), `z_joints_at(q)`,
  `sweep_message(episode)` (the run's input), `run_sweep_episode(episode) -> EpisodeLog`, `command_mismatch_ticks(log,
  jtc_log) -> int`, `sweep_gates(row, *, jtc_row=None) -> tuple[GateResult, ...]`.
- **Sweep metrics**: `tool_p95_mm` (as the touch rows); `tool_p95_outside_band_mm` = the p95 of |ref_tool_pos −
  tool_pos| (3-D, mm) over host ticks with trajectory time < t_B − 0.06 s (the band's ramp start; for `jtc_deployed` and
  `plain` the t_B of the same leg); `command_mismatch_ticks` (`plain` rows) = the number of host ticks at which any
  ServoCommand field (position, velocity, feed-forward, stiffness, damping, max_effort; NaN = NaN) differs from the
  `jtc_deployed` row's at the same leg and fraction (the logs' `cmd_*`, same length or every tick counts as differing).
- **Sweep gates**: S1 (`plain` rows) `command_mismatch_ticks` ≤ 0 (exact parity on every leg at every speed); S2
  (banded rows) `tool_p95_outside_band_mm` ≤ 1.10 × the `jtc_deployed` row's at the same leg and fraction (no JTC value
  → not passed).

#### 9.11.7 Study size, the ledger and its sidecar

**The enumeration** (`episodes()`: scene → pose → speed → stiffness → reaction → controller, round 1's order):

| scene | controllers | poses | speeds (mm/s) | contact stiffness (N/mm) | reactions | episodes |
|---|---|---|---|---|---|---|
| free | all five | R1-R3 | 10, 20, 50, 100, 200, 340 | — | none | 5 × 3 × 6 = 90 |
| belt | the first four | R1-R3 | the six | 2.7, 20 | none, watch_lift | 4 × 3 × 6 × 2 × 2 = 288 |
| belt | `soft_z_03` | R1-R3 | the six | 2.7, 20 | none | 3 × 6 × 2 = 36 |
| item_early | the first four | R1-R3 | the six | 2.7, 20 | none, watch_lift | 288 |
| post | the first four | R1-R3 | 340 | 100 | none, watch_lift | 4 × 3 × 2 = 24 |

726 touch episodes (`BELT_STIFFNESS_N_MM = (2.7, 20.0)`: today's touch-off readings; round 1's 100 N/mm assumption
flipped 9 of 216 row verdicts against 20 N/mm, all at 100-340 mm/s, and no headline, so it stays only on the post) + 80 sweep episodes = **806** (≤ 900). Sequential by default;
`--workers` at most 2 under `taskset -c 2-5,16,17` as §9.8.

**The ledger** `results/touch/results.json`, schema `robot-controllers/touch-2`, **under 2 MB** (`separators=(",",
":")`, every float in `metrics`, `gates` and `summary` at 6 significant digits): `generated` (§9.8's fields plus
`run_id`, the UTC start stamp `YYYYMMDDTHHMMSSZ`), `definition` (everything in §9.11 as data: controllers and their
columns' rules, `SOFT_FACTORS`, `CAP_ONLY_MARGIN_NM`, `real_poses` (`REAL_POSES` by name), z_joints and
cap_only_joints per pose, `lookahead` = `{"ms": TOUCH_LOOKAHEAD_MS, "layout": <the spec name>}`, the watch (margins, baseline, debounce, judge fraction, the lift), the
sweep's legs, fractions, rated speeds and time scales, the gates), `rows` (one per touch episode in `episodes()` order:
fields, `key`, `touched`, `touch_t`, `metrics`, `gates`, `passed`, `events`; **no `trace`**; built by
`touch_row(episode, log)` as round 1, which no longer adds the trace), `sweep_rows` (one per
`sweep_episodes()`: fields, `key`, `metrics`, `gates`, `passed`), `summary` (`safe_touch_speed`, `headline`, `g1`,
`g1b`, `g4`, `continuity` (soft_z_03 against round 1's soft_z: reach and stall counts), `sweep`), `outputs`
(`report_html`, `hero_video`, `traces`: absolute paths; `traces_sha256`).

**The sidecar** (outside git): `/archive/datasets/robot_controllers/touch/<run_id>/traces.json.gz`, gzip JSON
`{"schema": "robot-controllers/touch-2-traces", "run_id", "traces": {<row key>: {...}}}`, every touch row's trace as
§9.8 (1 kHz, 4 significant digits, `t`, `tool_force_n`, `tool_z_err_mm`, `gear_ratio.<joint>`), its window from 50 ms
before the touch (or the planned touch) to 0.5 s after it, extended on a row with a `watch_stop` to the lift's end +
0.3 s. The report builder (`docs/build_touch_report.py`) reads the ledger, opens `outputs.traces`, checks its sha256 and
`run_id` against the ledger, and fails loudly (naming the path) when it is missing: the report is buildable from ledger
+ sidecar alone.

**Round 1's 28 MB ledger commit `07e6a41` must be replaced before any push** (its traces would sit in history for
good): the dispatcher's step, not the builder's (rewrite the branch so that commit carries the round-2 shape, or drop it
and commit the round-2 ledger, before the branch first leaves this machine). The builder only writes the new ledger.

#### 9.11.8 Gates, headline and report (round 2)

Every `Gate.why` starts with its label and a colon (`"G1b: ..."`, `"S2: ..."`), as round 1's do; `headline` reports
that label. Gates per row: free G1 (§9.7) and G1b; belt G2 and G2b (every reaction); item_early G3 (every reaction, the headline
reads `watch_lift`); post G4 on `watch_lift` (none on `none`, reported). **The headline** `safe_touch_speeds(rows)`: for
each of the first four controllers × belt stiffness (key `f"{controller}|{stiffness:g}|watch_lift"`, 8 keys), the highest
listed speed s such that at s and every lower listed speed, for every pose, the free row passes G1b, the belt
`watch_lift` row passes G2 and G2b, and the item_early `watch_lift` row passes G3; None when 10 mm/s fails (a missing
row or metric fails). `headline(rows) -> {controller: {"speed_mm_s", "stiffness_n_mm", "limiting"}}`: speed = the min
over the two stiffnesses (None if either is None), `stiffness_n_mm` = the one giving it (ties: 2.7); `limiting` (None
when 340 passes) = at s_fail (the lowest listed speed failing, at that stiffness) the first failing gate in the order G1b,
G2b, G2 (`first_hit_peak_n`, `gear_load_ratio_max`), G3 (`press_peak_n`, `gear_load_ratio_max`, `cap_hold_max_s`),
poses R1 → R3: `{"speed_mm_s", "gate", "metric", "pose", "scene", "measured", "drive"}`, `drive` = argmax_j
`gear_load_ratio.<j>` for a gear metric, argmax_j `cap_hold_s.<j>` for `cap_hold_max_s`, None otherwise.

**Report** (`docs/build_touch_report.py` → the main checkout's `reports/touch-ladder-<date>.html`): the headline table
first (per controller: the speed, the limiting gate and drive, in words); **the round-1 figure that showed the result
most clearly, kept**: for the item_early scene, worst `gear_load_ratio_max` (and per drive on hover) against touch speed
for all controllers on one axis, the rated line at 1.0 drawn, one panel per stiffness, `watch_lift`; the per-scene time
series as §9.8 (now from the sidecar); **the hero run is one where every shown controller touches** (belt or item_early
rows whose `touched` is true for every controller shown; the builder names the row it picked and why); G1/G1b and G4
tables; the trajectory-speed sweep table (leg × fraction: binding joint, duration, JTC tool p95, S1 parity, S2 per
banded controller); the continuity line (soft_z_03 vs round 1's soft_z).

#### 9.11.9 Write set and acceptance (round 2)

The builder writes `controllers/layout.py` (the columns), `bench/touch.py` (and a `bench/touch_sweep.py` if it wants, its names re-exported from `bench.touch`, where
the tests import them),
`bench/cli.py`, `metrics/touch.py`, `metrics/names.py`, `docs/build_touch_report.py`, `results/touch/`, the sidecar,
its own tests. Every `tests/test_acceptance_compliant_*.py` is **read-only to the builder** (round 1's, as corrected
in part A, and round 2's: `tests/test_acceptance_compliant_r2_controllers.py`, `_r2_reach.py`, `_r2_watch.py`,
`_r2_layout.py`, `_r2_sweep.py`, `_r2_ledger.py`, written and committed before the round-2 build), and so is
`tests/test_acceptance_compliant_common.py`; a test the builder cannot pass is reported FAIL with the reason, never
edited. Round-1 tests that
pin round-1 constants (the three controllers, the 720 enumeration, the round-1 headline and gate sets, the touch-1
ledger) skip when `STUDY_ROUND >= 2` and name their replacement; the rest run on both rounds.

#### 9.11.10 Open questions (round 2; none blocks the build)

1. **G1b is relative to the JTC**, not the brief's absolute 2.0 mm (§9.11.2's WHY). If Zach wants an absolute reach
   (the claw at the grasp height ± 2 mm), the deployed JTC fails it first: that is a gain or friction-model question
   for the arm, not this controller.
2. **The lookahead layout** is the board-gains one (P4s's family with the trajectory's effort), not the
   recommendation's P7 (computed-torque gains re-sent each tick), because P7's schedule would overwrite a stiffness
   column. Columns under `board_scheduled` are defined (a numeric cell wins) but not studied.
3. **Rated speed** is the three-gates lane's (`speed_envelope.RATED_VELOCITY_RAD_S`, 1920 / 1896 °/s), not robotparts'
   (the AD60's 3000 rpm input ÷ 10 = 1800 °/s; the GIM4305-10's 312 rpm = 1872 °/s). At 75-100 % the legs are a few ticks
   long; "0.1 to 1" may have meant a fraction of today's envelope (rated25) instead: a one-constant change.
4. **The surface stays at the grasp tip** (round 1's semantics) on the real poses; the real belt sat 7.6-9.7 mm lower.
   Placing the belt at `real_belt_z_m` would make the planned touch a 0-2 mm press; it is recorded, not used.
5. **The real watch's start-sample modes** (`--descent-guard` / envelope: judged from `judge_from_sample`, ramps
   included) are not modelled; the default judged mask is. With the guard off that is what runs.
6. **The hold after a trip** uses the deployed gains at the measured position; the real hold may keep the descent's
   gains file. A press with the arm's own weight on an item is then released only by the lift (G4's 0.2 s may need the
   lift sooner than the real 0.2 s hold allows: a finding, if so).

## Amendment 9 (2026-12-02: the C++ twin speaks contract v2; additive)

Zach, 2026-12-02: "For me success here looks like its the same. for the same inputs we get the same outputs, and its
faster!" Amendment 8 item 8 left the C++ twin on the law of §2; this amendment extends it. `JointTrajectoryControllerCpp`
now has the whole surface of `JointTrajectoryController`: `submit` (refusals as data, the same `Submission`, the same
detail text), `cancel_pending`, `predicted_state` (the same `PredictedState`), `time_remaining_s`, `pending`,
`drain_events` (the same `TrajectoryEvent`s, newest 1024 kept), `active_name` and the opt-in blend bounded at
`MAX_FADES`. Everything else of amendment 2 holds.

1. **The ruler.** `tests/parity_kit.py` and `tests/test_cpp_parity_submit.py` (committed before the port, `33b1830`,
   read-only to it) record seeded scenarios on the Python class and replay the very same calls on the twin; after every
   call the two transcript lines must be equal with every float written by `float.hex()` (types, exceptions and
   messages included). 259 cases pass, also with `PARITY_TOLERANCE=0` and with `PARITY_PROOF_DIR` set (the proof files
   byte-identical).
2. **What lives where.** The C++ law owns every piece of tick-path state: the clock, the active trajectory, the hold, the
   pending submission, the fade chain and the event backlog (`cpp/include/robot_controllers/joint_trajectory_controller.hpp`).
   The switching helpers of `controllers/_switching.py` are `switching.hpp` (with `sampling.hpp` under it), so the
   branching controller's port includes the same code. The ctypes adapter runs only the argument checks that need no
   controller state, with the Python helpers themselves (`TrajectorySampler`, `per_joint`, `JointSelector`,
   `check_dt`), so a refusal raises or reads exactly as the Python's; it keeps the trajectory objects alive while the
   law reads them (by an integer tag) and spells names, messages and event details from the numbers and integer
   references the law keeps. No allocation, lock or I/O in a C++ tick: a fade chain is at most 4 nodes of fixed
   capacity, the backlog a ring of 1024.
3. **The C ABI only grows.** Every v1 symbol keeps its signature and `rc_jtc_abi_version()` stays 1; the v2 functions
   are added beside them and `rc_jtc_features()` returns 2 (the adapter refuses a library without it). The header's v1
   calls (`load`, `replace_input`, `tick` and the readers) keep their signatures for the bam_ws moteus controller node;
   `JointTrajectoryController` grew (the event ring is about 56 KB), so hold it on the heap, not a small RT stack.
4. **One fix the ruler found.** The path-abort's choice of joint follows numpy's `nan_to_num`, which maps NaN to inf
   and inf to the largest finite double: a NaN joint outranks an infinite one (the v1 twin tied them).
5. **Faster where the law is the cost.** Measured on this machine, six joints (2026-12-02, one run; the Python
   numbers move by 10-20 % between runs): the law alone is about 0.5 us a tick (1.3 us with four fades running)
   against 14 us for the Python tick. Through the adapter a plain tick is only a little faster (12.6 us against
   14.4 us), because building the `ServoCommand` (about 9 us, which the Python pays too) and the ctypes call dominate;
   a submit every tick with four fades costs about 32 us against 178 us, and `predicted_state` 3 us against 7 to 9 us.
   The whole speed shows when a C++ caller drives the header directly.

## Amendment 10 (2026-12-02: the branching JTC in C++; additive)

Zach, 2026-12-02: "With 1 click I want to be able to switch between running the code stack in cpp or python." The pick
loop's controller, `BranchingJointTrajectoryController` (pick loop v1 contract C1), gets its C++ twin:
`robot_controllers.controllers.branching_jtc_cpp.BranchingJointTrajectoryControllerCpp`, the same constructor and the
whole public surface (`load`, `replace_input`, `splice`, `arm_branch`, `disarm`, `predicted_state`, `predicted_accel`,
`tick(state, dt, signals)`, `drain_events`, `diagnostics`, `clock_s`, `active`, `status`, `message`, `time_s`,
`active_input`, `trajectory`). It takes the Python module's own `Trigger` and `Branch` (callable guards included) and the
robot_msgs `ConditionalJointTrajectory` / `TrajectoryBranch` messages, returns its `ControllerEvent`s and raises its
`SpliceError`. Everything of amendments 2 and 9 holds.

1. **The ruler.** `tests/test_cpp_parity_branching.py` (committed before the port, `33b1830`, read-only to it): 252
   seeded scenarios in 15 families (triggers, branches by signals and by the measured state, nested branches, cascades
   of switches in one late tick, splices accepted and refused, starts exactly on the continuity tolerance and one float
   past it, the path-tolerance abort, 1 to 64 joints), plus the surface. After every call the two transcript lines are
   equal with every float written by `float.hex()`, the guards each call ran (which, in what order, with what state and
   signals) included. All pass, also with `PARITY_PROOF_DIR` set.
2. **What lives where.** The C++ law (`cpp/include/robot_controllers/branching_joint_trajectory_controller.hpp`, on the
   JTC's `sampling.hpp` and `switching.hpp`) owns every piece of tick-path state and makes every decision a tick makes:
   the clock and controller time, the active segment and its pending triggers and branches, the pending splice with the
   names it replaced, the hold and the events. The adapter owns words and Python objects. A plan reaches the law as
   data through staging calls (each trajectory by tag, each name, trigger and branch as an integer reference, each
   joint-name tuple as an interned id), and the law checks it (the continuity checks, in the Python's order) and adopts
   it on `load`, `splice` or `arm_branch`. A guard stays a Python callable: the law asks it through a callback with the
   branch's reference and the adapter calls it with the tick's own state and signals, so the order and number of guard
   calls are the Python law's. The adapter runs only the stateless checks with the Python helpers themselves
   (`_unpack`, `TrajectorySampler`, `per_joint`, `check_dt`, `JointSelector`) and hands their failures to the law, which
   says when in its order of checks each is raised.
3. **No allocation, lock or I/O in a C++ tick.** Plans are allocated when staged and freed (unreachable ones) on the next
   `load`, `splice` or `arm_branch`; the pending-branch lists are reserved for the largest list a tick can switch to;
   events go to a ring of 8192 and their name lists to a ring of 65536 entries. The Python law's event list is
   unbounded, so the adapter moves events out whenever the law reports the rings half full; only a single tick that
   fires more than 4096 events would lose the oldest.
4. **Its own library.** `cpp/branching_jtc_capi.cpp` builds `librobot_controllers_bjtc-<hash>.so` (on first use, into the
   same cache; `$ROBOT_CONTROLLERS_BJTC_LIB` overrides), so the JTC's C ABI is untouched. `rc_bjtc_abi_version()` is 1.
5. **Speed** (this machine, six joints, one run): the law is about 0.6 us a tick (clock reads included) against about
   9 us of Python law; through the adapter a tick costs about 15 to 18 us against 18 to 56 us, because the
   `ServoCommand` both build costs about 12 us. `predicted_state` takes about 10 us against 12 to 22 us, a splice about
   17 to 22 us against 26 to 36 us. As with the JTC, the whole speed shows when a C++ caller drives the header.
6. **What the ruler cannot tell apart** (a mutation check left these alive, each equivalent on every reachable state the
   scenarios build): the non-inclusive crossing test after a tick, `processed_to` after a decision, and sampling a
   candidate's start held or not (they differ only for a one-sample splice or branch, which no scenario reaches past
   its joint-name check). The C++ follows the Python there line by line.

## Amendment 11 (2026-12-02: the C++ twins after breaker round 1; additive)

Two independent breakers (`tests/test_cpp_parity_fuzz_numeric.py`, `tests/test_cpp_parity_fuzz_sequences.py`, read-only
to the port) found where the twins of amendments 9 and 10 still differed from the Python laws, all at edges. Each is
now the Python's behaviour:

1. **What the Python law does beside its numbers is the twin's too.** `sampling.hpp` keeps a per-thread record
   (`PythonEffects`): where the Python would raise (`IndexError` out of the sampler's bisect at a NaN time, e.g.
   `predicted_state(nan)` or `inf - inf` once the clock has overflowed; `ZeroDivisionError` / `OverflowError` of
   `curvature / blend_s**2` for a blend under about 1.5e-162 s or over about 1.34e154 s) and which numpy ufunc calls
   would warn (overflow, invalid value, divide by zero; "scalar ..." for numpy scalars), in the Python's order. The
   C ABI hands each call's record back (`EffectsOut`, `EffectsCall` keeps nested calls apart) and the adapters warn or
   raise from it under `numpy.geterr()`, so `python -W error` and `numpy.seterr(all="raise")` raise on both. Underflow
   is not tracked (numpy ignores it by default).
2. **The state is read where the Python reads it.** The adapters read the measured state before the call but pass its
   failure to the law (`StateRead` bits), which raises it after the clock, the events, the switch and the sample, as
   the Python's `_command_at`. Amendment 2 item 5 is withdrawn: the state after such a tick is the Python's.
3. **Zero joints run**, as on the Python laws (no `kNoJoints` refusal).
4. **Branching: events are an unbounded queue**, as the Python's list (capacity reserved at every load, splice, arm
   and drain for every event the held plans can still fire, so a tick still never allocates); `rc_bjtc_backlog`
   sizes the drain, so no event with many dropped names stalls the queue. A trigger's payload is copied as it fires
   (a callback), a guard closing over its controller sees the live status, message and trajectory, and a guard may
   call `load` / `splice` / `arm_branch` / `disarm` on its own controller: the decision goes on with the segment it
   began on, nothing the tick holds is freed before the tick ends, and a load pauses the tick (`kNeedState`) so the
   state is read for the joints now loaded. A guard that ticks its own controller is refused with RuntimeError.
5. **Branching: plan members are read in the Python's order.** The splice and arm checks that need no plan run
   first (`rc_bjtc_splice_check`, `rc_bjtc_arm_check`); a member whose attribute raises is staged as a deferred error
   and raised where `_check_branches` or `_Segment` reads it; staging and the law's checks use work lists, not
   recursion, so plans nested 1000 deep load.
6. **Attributes written after the build act as on the Python laws:** `config.blend_s` is read at every switch and
   prediction, `path_tolerance_rad` / `max_effort_nm` are the build-time settings, `continuity_tol_rad(_s)` are read at
   every check, `time_s` and `active_input` can be written. `submit(measured=...)` broadcasts a short position vector
   as numpy does (or raises numpy's own ValueError) and never reads past its end.
7. **The C ABI only grows.** JTC: `rc_jtc_tick4`, `rc_jtc_predict2`, `rc_jtc_submit2`, `rc_jtc_effects_size`;
   `rc_jtc_features()` is 3, `rc_jtc_abi_version()` stays 1 and every earlier symbol is unchanged. Branching:
   `rc_bjtc_tick2`, `rc_bjtc_tick_finish`, `rc_bjtc_load2` / `splice2` / `arm2` / `predict2` / `predict_accel2`, the two
   checks, `rc_bjtc_stage_branch2`, `rc_bjtc_stage_bad_triggers`, the setters, `rc_bjtc_backlog`, `rc_bjtc_raised_ref`;
   `rc_bjtc_abi_version()` stays 1 (the PlanCheck `branch` field now carries the branch's name reference). The
   effects record is a `thread_local` in the headers; a C++ caller that never reads it pays a few comparisons a tick.

## Amendment 12 (2026-12-02: the C++ twins after breaker round 2; additive, amends 11 items 1 and 6)

Breaker round 2 (the same two files, extended) found the twins raising, warning and copying differently from the
Python laws. Each is now the Python's behaviour:

1. **A numpy error stops the law where it stops the Python law** (replaces amendment 11 item 1's record and replay).
   Every numpy ufunc call that raises a floating-point flag goes, as it happens, to a sink the adapters install once
   per library (`rc_jtc_set_numpy_sink`, `rc_bjtc_set_numpy_sink`; `robot_controllers::NumpySink`), which does what
   numpy does under the caller's `numpy.errstate` and warning filters: ignore, warn (a RuntimeWarning from the Python
   law's own line, so "default" / "module" / "once" filters count as on the Python law), print to the C stderr, call
   or log the errcall, or raise. When it raises, the law records `Fault::kNumpy` and stops at its next check, which
   sits right after each numpy call that can be followed by a change of state (the path-tolerance subtraction, the
   start and continuity checks of `submit`, `load`, `splice` and `arm_branch`): a tick, submit or plan that numpy made
   raise changes nothing the Python's would not have. There is no record any more (no 512-call cap); `EffectsOut`
   keeps its layout with `count` 0. Flags are numpy's own: overflow, invalid value (a signaling NaN operand included),
   divide by zero, and underflow (a tiny product or quotient that was inexact, read from the FPU on that rare path).
2. **Every public call of a header law starts with no fault** (`begin_law_call`): a prediction at NaN through the
   header or the earlier C ABI no longer stops every later tick on the thread. A guard's or a trigger's callback runs
   inside an `EffectsShield`, so what it does to other controllers through the header leaves the tick's fault alone.
3. **Attributes the Python laws keep as plain attributes and their laws read:** the JTC twin's `status` (written, the
   law compares it: `Status::kOther` for anything but the three), `active_name` (the done and aborted events carry
   it) and `active_input` (counted on from what was written, +1 per switch); the branching twin's `status`,
   `active_input` (a Python number counted on from the law's `starts`, never a C int), `time_s` written as an int (shown
   and carried by events until a tick adds dt; `BranchingEvent::pad` marks it) and the continuity tolerances as None
   (that check off), one value, or one per joint (numpy broadcasting; a shape it cannot broadcast raises numpy's own
   error, `PlanError::kTolerance`).
4. **Branching: after a load whose plan raised as its segment started**, the segment that runs on keeps its own start
   time (`Segment::start_time`, read by the tick and `predicted_accel`), and a tick whose switch changes the joints
   pauses (`kNeedState`) so the state is read for the joints now loaded, as Python's `_command_at` reads it. A trigger
   is read where the Python reads it: `at_s` when its segment starts, `name` and `payload` as it fires (an int at_s
   reaches the event as given).
5. **A measured position that cannot make the hold** (one value for several joints, from a JointState look-alike):
   off the path both laws mark themselves aborted and raise the hold's own ValueError, with no hold and no event
   (`kStateHoldRaises`, tick codes -6 / -9).
6. **More joints than 64** are refused with the JTC twin's ValueError by the branching twin too (`kSettings`).
7. **Copies.** `copy.deepcopy` and `pickle` work on both twins as on the Python laws: the JTC law is trivially
   copyable (`rc_jtc_save` / `rc_jtc_restore`, `rc_jtc_state_size`), the branching law serialises its plans by index
   (`rc_bjtc_save` / `rc_bjtc_restore`), and `rc_jtc_rebind` / `rc_bjtc_rebind` point every sampler of a trajectory tag
   at the copy's arrays. The bytes are for a library of the same build.
8. **The C ABI only grows.** JTC: the calls above and `rc_jtc_set_active_name`, `rc_jtc_set_status`;
   `rc_jtc_features()` is 4, `rc_jtc_abi_version()` stays 1. Branching: the calls above and `rc_bjtc_features()` (2),
   `rc_bjtc_set_tolerance`, `rc_bjtc_set_time2`, `rc_bjtc_time_mark`, `rc_bjtc_set_status`, `rc_bjtc_starts`;
   `rc_bjtc_abi_version()` stays 1. Every earlier symbol keeps its signature.

## Amendment 13 (2026-12-02: the language line's rows, `cpp_available`, the call log; additive)

Zach, 2026-11-25: "Switching between python and cpp should be a single line change in your robotics stack"; 2026-12-02:
"for the same inputs we get the same outputs, and its faster". `robot_msgs.language` (robot_msgs 0.19) is that line; this
package declares its two switchable parts to it.

1. **Two `[[implementations]]` rows in `robot-sdk.toml`**, one per controller, each with `python` (the reference and the
   lookup key), `cpp` (the ctypes adapter class), `cpp_available` and `parity = "tests/test_cpp_parity*.py"`:
   `JointTrajectoryController` -> `JointTrajectoryControllerCpp`, `BranchingJointTrajectoryController` ->
   `BranchingJointTrajectoryControllerCpp`. The line reads the parity files and never runs them; it stops at the first
   test file that names both sides, smallest first (today `test_cpp_parity.py` for both).
2. **`cpp_available(*args, **kwargs)`** in `joint_trajectory_cpp.py` and `branching_jtc_cpp.py`, called with the
   controller's build arguments or none (`trajectory` may be None for the branching controller). It loads the library
   (building it into the cache on first use, as the constructor would) and answers `""`, or one sentence with no
   trailing period (the line wraps it in its own sentence): no C++ compiler found ($CXX, c++, g++, clang++), the C++
   controller failed to compile: <the compiler's first stderr line>, the library could not be loaded: <first line>, or
   the trajectory has N joints, more than the 64 the C++ controller holds. The library check comes first, so with no
   arguments and with build arguments the sentence is the same when C++ cannot run at all. It never raises for these
   cases; the exceptions `NoCompiler` and `CompileFailed` (both RuntimeError, messages unchanged) let it tell them apart.
3. **Asked python, nothing of C++ is touched**: no adapter module is imported, no library loaded, nothing compiled (the
   rows are read from `robot-sdk.toml`, not by importing the twins).
4. **The call log is the proof across languages** (`controllers/call_log.py`): the same seeded scenario per controller
   built once through the line asked "python" and once asked "cpp" writes byte-identical logs apart from `#` comment
   lines, whose first names the implementation that ran; a twin command one ULP off at one tick is reported as "the
   controller answered differently to identical inputs". Ruler: `tests/test_language_rows.py`.

## Amendment 14 (2026-12-04: the C++ twin catches up with the JTC's windows, dwell exits and `prediction()`; additive)

Main grew the Python `JointTrajectoryController` after amendment 9 (`prediction()`, per-submit `ToleranceWindow` path
tolerance, per-submit `DwellExit` with `tick(..., signals=)`), so the language line could no longer choose the twin.
`JointTrajectoryControllerCpp` now has that surface too, bit for bit; everything of amendments 9 to 13 holds.

1. **The ruler.** `tests/test_cpp_parity_windows.py` (committed before the port, `e6d6371`, read-only to it) drives
   `test_cpp_parity_submit.Walk` with windows (constructor, `submit`, `replace_input`; every malformed kind), dwell exits
   (jumps, a pending switch capping one, a condition that raises, every malformed kind, the `TypeError` submit raises
   on `float(None)`) and predictions taken and asked any number of calls later, compared after every call by
   `parity_kit`; 141 cases, green Python against Python and red on a twin that drops the window from the abort message
   or answers predictions live. `tests/test_parity_kit.py`'s line coverage of the JTC law counts this ruler too.
2. **What lives where.** The law owns which window and which dwell holds the clock, the jump, the cap at a pending
   switch and the `dwell_ended` event; a trajectory's windows and exits are rows of numbers it reads in place
   (`WindowsView`, `ExitsView`), kept alive by the adapter with the trajectory, by its tag. The adapter resolves them
   with the Python law's own `_resolve_windows` / `_resolve_exits`; the law applies a refusal (`bad_tolerance`,
   `bad_dwell_exit`) or a raise in the Python's order, after every other check. A condition is a Python object: the law
   asks it through `ConditionFn`, exactly when and as often as the Python asks it, and its repr is taken as it holds
   (the Python's f-string). `prediction()` is the law's `Prediction` struct (what `predicted_state` reads, copied into a
   buffer of the adapter's, no allocation in C++); `PredictionCpp.predicted_state` runs the very code of
   `JointTrajectoryController::predicted_state` on it, from any thread.
3. **The C ABI only grows**: `rc_jtc_features()` is 5 (`rc_jtc_tick5`, `rc_jtc_submit3`, `rc_jtc_set_windows`,
   `rc_jtc_worst_limit`, `rc_jtc_abort_window`, `rc_jtc_rebind_extras`, `rc_jtc_prediction_*`); `Event` gained the abort's
   `window` and `SubmitResult` what a deferred raise was (both layouts checked by size). No allocation in a tick.
4. **Speed unchanged**: six joints, 20,000 ticks, best of five, before and after on the same loaded machine: the law
   alone 501 ns a plain tick and 521 ns guarded, both times; the adapter's tick 11.1 / 12.1-12.2 us both times.
5. **A Python-law quirk the twin keeps** (reported, not fixed here): `_resolve_exits` checks a dwell window against the
   trajectory's times minus `t[0]`, while `_exit_dwell` compares it with the clock, which runs on the trajectory's own
   `t` axis; for a trajectory whose `t[0]` is not 0 the two disagree. Also, `submit` lets a `TypeError` from
   `float(DwellExit.start_s)` escape (it catches only `ValueError`), where a malformed `ToleranceWindow` is a refusal.

## Amendment 15 (2026-12-10: bring-up controllers for a homed, calibrated joint: a pose hold and gravity compensation; additive; ruler written before the build)

Zach, 2026-12-10 (Milestone 2): a *"calibrated, homed robot"* that is ready to go needs *"controllers and the behaviour
tree"* and no task software, and every package is ratcheted and released: *"define good, then achieve good then
release"*. Standing rules this amendment builds on: the real arm runs PD + feed-forward only, never an integrator
(2026-11-13: fix a steady error *"with homing, FF or stiffness"*); torque caps come from the datasheet (2026-11-13);
the boards never limit performance (2026-11-30). Everything of amendments 1 to 14 holds; nothing existing changes.

### 15.1 The box `JointState → ServoCommand` (`registry.JOINT_STATE`)

"Stay at this pose" is one input, a robot_msgs `JointState` (the joints by name and their pose), so the two
controllers below are one black box. Both are built as `Class(joint_state, config)`, tick as every controller does,
never finish (`status` stays `running`) and send PD + feed-forward only: a `ServoCommand` has no integral field, and
neither controller accumulates an error.

| name | class | config | runs_on | law |
|---|---|---|---|---|
| `joint_hold_controller` | `controllers.joint_hold:JointHoldController` | `JointHoldConfig` | board | position = the pose, velocity = 0, feedforward = `feedforward(pose, 0, 0)` (0 without a model), stiffness / damping / max_effort = the config's (None = the board's own). It keeps no state: every tick sends the same command whatever it is shown. |
| `gravity_compensation_controller` | `controllers.gravity_compensation:GravityCompensationController` | `GravityCompensationConfig` | board | feedforward = `feedforward(q, 0, 0)` at the measured pose, plus a weak board spring (`stiffness_nm_rad`, `damping_nm_s_rad`) to a setpoint the joint drags along: the setpoint latches the first measured pose (never the message's, so a stale message cannot pull the arm), and while a joint is being moved it is pulled to within `band_rad` of the measured pose. A joint starts being moved above `moving_rad_s` and stops after `still_for_s` below `still_rad_s`. |

- **`JointHoldConfig`**: `feedforward` (a `models.FeedforwardModel`, evaluated at zero velocity and acceleration: its
  static part), `stiffness_nm_rad`, `damping_nm_s_rad`, `max_effort_nm` (each per joint or one value; None = the board's).
  The pure function is `hold_command(joint_names, pose_rad, config) -> ServoCommand`. It is a hold, not a move: build it
  at the pose the joint is at (the end of the trajectory that brought it there).
- **`GravityCompensationConfig`**: `feedforward`, `stiffness_nm_rad` (200), `damping_nm_s_rad` (0.3) (the pendulum's
  values from the source below), `band_rad` (0.3°), `moving_rad_s` (0.05), `still_rad_s` (0.01), `still_for_s` (0.1),
  `max_effort_nm`. The pure function is `gravity_compensation_tick(memory, q, qd, dt, joint_names, config) -> (memory,
  ServoCommand)` over a frozen `GravityCompensationMemory` (setpoint, which joints are being moved, how long each has
  been still); the class only carries that memory between ticks. `diagnostics()` reports
  `gravity_residual_nm.<joint>` = stiffness × (setpoint − measured): the spring torque, which while the joint is still
  is what the model is missing (less whatever dry friction carries). Reported, never fed back.
- **Source.** The law is `/home/bam/gravity_compensation_controller_agent` `solutions/S007-report-residual` (the command
  of `S006-drag-hysteresis`, plus the residual report), the best admissible solution on that box's ruler v2 (dev 5.74
  N·m of hand effort, holdout 4.47; pendulum hold drift 0.002 to 0.003°). The box's per-joint gains become the config.
- `torque_feedback_controller` (zero stiffness, the whole law as a host torque) stays planned in the JointTrajectory box.

### 15.2 The pendulum's torque cap and hold gains (`bench/pendulum.py`, additions only)

- **`pendulum_torque_cap_nm()`** derives the cap from the three parts' datasheets (robotparts ids in the WHY comment):
  motor peak torque 1.3 N·m (JMC 60ASM200 selection list) × 10 (AD60-G10 ratio) × 0.97 (its efficiency) = 12.61 N·m,
  below the gearbox's 18 N·m peak rating and the board's 100 A × 0.09 N·m/A × 10 = 90 N·m, so the motor binds; the
  twin's 12.6 N·m is that number. **`pendulum_rated_torque_nm()`** = 0.64 × 10 × 0.97 = 6.21 N·m: a continuous hold
  stays under it.
- **`pendulum_hold_feedback()`** = `PD(700, 17.2)` (N·m/rad, N·m·s/rad), sent with every command (moteus kp / kd per
  command), not flashed. WHY 700: with dry friction and no integrator a joint stops wherever the spring torque falls
  inside the friction band, so the steady error is about friction / stiffness; 2 × the identified Coulomb torque
  (0.612 N·m) over the 0.1° gate is 701 N·m/rad. The CAN 11 board's as-found gain is 127.3 N·m/rad (kp 800 per rev, config-write receipts; the older 63.7 / 400 per rev was stale after the 11-30 re-flash), which leaves about 0.25°. The real joint limit-cycles above about 254.6 N·m/rad (509 oscillates at 10 °/s, 700 limit-cycles); 254.6 is the kept quiet rung, and with gravity and friction feed-forward it holds within 0.06° worst. Damping is
  critical on the identified axis inertia: 2·√(700 × 0.1057). Never run on hardware: 11 × the flashed stiffness is a
  twin result until the rig's owner tries it.

### 15.3 The hold rung `B1.PendulumHold` (`bench/bringup.py`, CLI `robot-controllers bringup`), frozen before it runs

The `pendulum` plant from its home (the gravity bottom, board +0.263 rad), host 100 Hz, the bench's rack timing with
0.3 ms of wake jitter, seed 0. One 8 s run: **hold 2 s at 0°, move 1 s, hold 2 s at 45°, move 1 s, hold 2 s at 90°**
(degrees up from the bottom). A move is a minimum-jerk `JointTrajectory` (10 ms samples) run by `LayoutController`
with `pendulum_feedforward("rigid_body_coulomb", model_error)` on the plan and `pendulum_hold_feedback()` on the board;
a hold is `JointHoldController` at the move's end pose with `pendulum_feedforward("gravity", model_error)` and the same
PD. WHY arrive by a move: a joint placed at rest on its setpoint is held there by dry friction alone (1.12 N·m on the
twin, more than a 10 % gravity error), so that test cannot fail.

Per hold, over its last 0.5 s, on the true joint: `hold_error_deg` = max |q − pose|, `hold_speed_deg_s` = max |q̇|,
`hold_torque_nm` = max |board torque|. Over the run: `peak_torque_nm`, `saturation_share` (% of samples at the cap).

| Gate | Pass when | Variant |
|---|---|---|
| `hold_error_deg` ≤ **0.1** | at 0°, 45° and 90° | `nominal`: the identified model as it is (3 % under the twin's truth) |
| `hold_error_deg` ≤ **0.5** | at 0°, 45° and 90° | `gravity+10%` and `gravity-10%`: `ModelError(0.10)` with the seed that gives each sign, on every model the run uses |
| `hold_torque_nm` ≤ `pendulum_rated_torque_nm()` and `saturation_share` == 0 | every variant | a hold inside the motor's continuous rating, a run that never clips |
| **mutant** `ff_zeroed` fails `hold_error_deg` ≤ 0.1 at 45° and at 90° | the holds send no feed-forward (the moves keep theirs) | the gate can fail: without the gravity term the PD alone sags |

`run_pendulum_hold(*, model_error=None, hold_feedforward="gravity", seed=0) -> dict` runs one variant
(`hold_feedforward=None` is the mutant) and returns its ledger row; the ruler is `tests/test_bringup_pendulum_hold.py`,
committed before `bench/bringup.py` and `controllers/joint_hold.py` and read-only to them.

### 15.4 Gravity compensation on the pendulum: the source box's result, reproduced

`run_pendulum_guide(case, ...)` replays the source box's six **dev** pendulum cases (`GUIDE_CASES`: start pose, guide
targets, model, seed, copied from its `ruler/cases.py` at `b6bfb3d`): 1.0 s untouched, a scripted hand guiding the
joint 10 to 40° over 2.5 s (`Kh` 60 N·m/rad, `Dh` 3 N·m·s/rad, at most 6 N·m), release, a 3.0 s hold; `two` repeats the
guide and hold. Models: `exact`, `link_error` (`ModelError(0.10)`), `payload` (the truth carries an unknown 0.5 kg at
the 0.339 m tip). The hand and the payload are that box's `ruler/plant.py`, ported onto `PendulumPlant` in
`bench/bringup.py` (`GuidedPendulumPlant`); the metrics are its `ruler/score.py`'s: `hold_drift_deg` = max over the
hold windows of max |q(t) − q(window start + 0.3 s)| (true q), `hand_effort_nm` = RMS hand torque over the guide
windows, `peak_speed_rad_s` = max |q̇| outside them.

Gates (the box's, unchanged): `hold_drift_deg` ≤ **0.5**, `peak_speed_rad_s` ≤ **0.5**, |feedforward| ≤ the torque
cap on every tick. And the reproduction: each case's `hold_drift_deg` within **0.002°** and `hand_effort_nm` within
**2 %** of the box's recorded S007 dev scorecard (`BOX_RECORD`). Mutant: a setpoint that follows the measured pose on
every tick (no spring) fails `hold_drift_deg` on a model-error case. Ruler: `tests/test_gravity_compensation.py`,
committed before `controllers/gravity_compensation.py`.

### 15.5 The ledger (`results/bringup_pendulum/results.json`, schema `robot-controllers/bringup-1`)

```json
{"schema": "robot-controllers/bringup-1",
 "generated": {"commit": "...", "dirty": false, "robot_msgs": "0.31.0 @ sha", "host": "...", "python": "...",
               "mujoco": "3.11.0", "date": "2026-12-10"},
 "plant": {"name": "pendulum", "torque_cap_nm": 12.6, "rated_torque_nm": 6.21, "hold_feedback": {"kp_nm_rad": 700.0, "kd_nm_s_rad": 17.2}},
 "hold": {"rung": "B1.PendulumHold", "angles_deg": [0, 45, 90],
          "rows": [{"variant": "nominal", "mutant": false, "holds": [{"angle_deg": 0, "hold_error_deg": 0.0, ...}],
                    "metrics": {...}, "gates": [...], "passed": true}]},
 "gravity_compensation": {"source": "gravity_compensation_controller_agent S007-report-residual @ b6bfb3d",
          "rows": [{"case": "P01.exact.one", "metrics": {...}, "box_record": {...}, "gates": [...], "passed": true}]},
 "summary": {"hold_passed": true, "hold_mutant_caught": true, "gravity_compensation_passed": true,
             "hold_error_deg_max": 0.05, "hold_drift_deg_max": 0.003}}
```

Every row's `passed` is "every gate passed". A mutant row is in the ledger with `"mutant": true` and must read
`"passed": false`: `summary.hold_mutant_caught` says the gate caught it. Gate rows are `bench.types.gate_rows`' shape. `robot-controllers bringup` rewrites the file.

### 15.6 Write set

New: `controllers/joint_hold.py`, `controllers/gravity_compensation.py`, `bench/bringup.py`, the two rulers,
`results/bringup_pendulum/`. Additions only: `bench/pendulum.py` (§15.2), `bench/cli.py` (the `bringup` command),
`registry.py` (the box and its two specs, with this amendment). Untouched: `controllers/joint_trajectory.py`, every
existing rung, gate, metric name and ledger.

**Not measured here** (known gaps): real hardware (the twin only; the hold gains and both controllers have never run on
CAN 11); a push against the hold (the pendulum plant takes no pushes); the controllers through like_keras's part
component (Milestone 1's seam, another lane); the box's UR5e cases and its 4.0 N·m hand-effort target (unmet there too).

## Amendment 16 (2026-12-10: point-to-point moves on calibrated vs nominal parameters, `B2.PendulumAToB`; additive; ruler written before the build)

Zach, Milestone 2: *"machines that can just move around smoothly, accurately, fast; not doing any particular task"*.
Everything of amendments 1 to 15 holds; nothing existing changes. PD + feed-forward only (ki = 0); gates from the
joint's true angle on the twin; degrees wherever a person reads an angle.

### 16.1 Parameters and the record (`bench/a_to_b.py`, `bench/calibration_record.py`)

- A parameter set is plain `"can11_hinge.<name>" -> SI value` pairs in sim2real's record vocabulary (`gravity_moment`,
  `armature`, `coulomb_friction`, `viscous_friction`, `kt_scale`) plus `link_inertia` and `gravity_zero_angle`.
  `nominal_params()` is the parts-derived description (bam_ws 9a1e6694c `PendulumCan11`: the identified link, m·g·r =
  4.66 N·m; composed armature 4.5e-3 kg·m²; no friction; kt 1). `twin_truth_values()` is `PENDULUM_TRUTH` in that
  vocabulary.
- `twin_calibration_record()` builds a sim2real `CalibrationRecord` (schema `sim2real.unit-calibration/1`) of the truth,
  made against `params_hash(nominal_params())`. `calibrated_params(record)` writes it to a fresh
  `<hardware folder>/calibration/`, reads it back with `read_state` and returns `UnitState.params(nominal)`; a record
  the reader refuses raises ValueError. sim2real is test-only: imported from an installed package, else from commit
  `130af5b` of `$SIM2REAL_REPO` via `git archive`; importing either module never imports it.
- `ParamsFeedforward.from_params(params)`: physical torque = m·r·g·sin(q − zero) + (link + armature)·q̈ + viscous·q̇ +
  Coulomb·tanh(q̇ / 0.002); `kt_scale` is not a model term but the driver edge's belief (`run_a_to_b` builds
  `PendulumPlant(kt_scale=<the set's kt_scale>)`; the mutant 1.0), and the ledger's `feedforward_peak_nm` is the
  board torque sent (÷ kt_scale), compared with the board's cap. WHY the 0.002 rad/s band (not FF_MODEL's 0.05): the term runs on the plan's
  velocity, and a wide band fades it at the ends of slow moves, so the joint sticks short by friction / stiffness.

### 16.2 The cap, the limits and the moves

- The cap is **4.0 N·m** (`A_TO_B_TORQUE_CAP_NM`), what CAN 11 ran under at Milestone 1, not the datasheet's
  12.61. Amended 2026-12-10 (Milestone 2): the real joint's cap is now the datasheet value
  (`BOARD_CONFIGURED_TORQUE_CAP_NM` = 12.416 N·m, the hardware folder's `cap_nm`), so 4.0 is this rung's own
  planning cap and its results read "under a 4.0 N·m cap", no longer "at the joint's limit". Holding horizontal needs 4.25 N·m on the twin (4.66 on the rig), so
  the tour stays within ±20° of the bottom: `(0, 20, −20, 10, −10, 0)`°, moves of 20, 40, 30, 20 and 10°.
- `move_limits(params)` (robot_joint_limits' rules): velocity = 3200 r/min / 10 = 33.5 rad/s (`motor_speed`);
  acceleration = (cap × 0.75 − Coulomb − worst gravity on the tour) / inertia, board torque
  (`acceleration_from_torque`; a quarter of the cap kept for the PD); jerk = acceleration × 10 Hz (`jerk_from_mode`,
  f1 unmeasured). The moves are planned on the CALIBRATED limits for every variant: planned on the nominal description
  they would ask the true joint for 5.0 N·m (recorded as `nominal_plan`), so nominal runs the calibrated plan, which is
  generous to it.
- A move is the shortest minimum-jerk `JointTrajectory` inside those limits (exact velocities and accelerations, 5 ms
  samples); a speed fraction f plays it 1/f as slow (velocity × f, acceleration × f², jerk × f³).

### 16.3 The rung `B2.PendulumAToB`, frozen before it runs

The `pendulum` plant with the 4.0 N·m board, host 100 Hz with 0.3 ms jitter, seed 0: a 0.3 s hold, then each move by
`LayoutController` (`Layout("plan", "board", lookahead_s=0.0055)`, feedback `pendulum_hold_feedback()` = PD(700,
17.2)), each followed by a 1 s `JointHoldController` dwell at B with the same model's static part. Variants:
`calibrated`, `nominal`, `ff_zeroed` (no feed-forward anywhere, the mutant), at 25 / 50 / 100 %.

| Gate | Pass when |
|---|---|
| `tracking_p95_deg` ≤ **0.075** | p95 over every move of \|q − reference\|, reference = the move played from its first tick |
| `settle_error_deg` ≤ **0.03** | max over moves of \|q − B\| over the last 0.25 s of the dwell |
| `saturation_share` == 0, `feedforward_over_cap` ≤ 1 | the board never clips; no feed-forward over the cap |
| `acceleration_over_limit`, `jerk_over_limit`, `velocity_over_limit` ≤ 1 | the commanded move inside the f-scaled limits |

WHY the bounds (measured 2026-12-10): calibrated tracked 0.010 / 0.021 / 0.048° and settled ≤ 0.008°; 0.075 keeps
1.5× at the top speed, 0.03 keeps ~4× and beats the real board's 0.33° (nominal PD, Milestone 1) tenfold. Nominal
measured 0.097 / 0.101 / 0.121° and 0.088°: it fails at every speed. Required: calibrated passes at every speed,
nominal fails at least at 100 %, every `ff_zeroed` row fails. Ruler: `tests/test_a_to_b_pendulum.py`.

### 16.4 The ledger (`results/a_to_b_pendulum/results.json`, schema `robot-controllers/a-to-b-1`)

`generated` as §15.5; `plant` (cap, feedback, host, lookahead); `a_to_b` (tour, speeds, limits, bounds, both parameter
sets, the record's `to_dict()`, `nominal_plan`, the nine judged rows, each with `moves`, `metrics`, `gates`, `passed`);
`summary` (`calibrated_passed`, `nominal_failed_at_top_speed`, `mutant_caught`, and the worst numbers).
`robot-controllers a-to-b [--out PATH]` rewrites it; `docs/plot_a_to_b_pendulum.py --out DIR` writes a PNG per speed.

**Not measured here:** real hardware (twin only; PD(700, 17.2) and the 0.002 rad/s friction band have never run on
CAN 11); Stribeck and pre-sliding friction (the twin has neither); moves through horizontal (the 4.0 N·m cap forbids
them; raising the cap toward the datasheet's 12.61 is a board setting for the rig's owner).
