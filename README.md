# robot_controllers

**Landing page: [zacharyyamaoka.github.io/robot-controllers](https://zacharyyamaoka.github.io/robot-controllers/)**

Robot controllers as black boxes: a robot_msgs message in, a `ServoCommand` out, each one benchmarked on a ladder of rungs for performance and cost.

1. **Grouped by what goes in and out.** A controller is anything that loops reading joint state and emitting a `ServoCommand`. Controllers that take the same input message and emit the same output are one black box, so they are swapped and compared with each other on the same rungs.
2. **A ladder of rungs.** Free-space motion, fast motion, impact into a moving conveyor belt at three speeds, a sideways push, rapid replanning, a host stall, and the host loop at 50 and 500 Hz. Every rung has fixed gates and one objective.
3. **Performance and cost.** Tracking error, contact force, loop timing and health beside compute time per tick and bus load, so for a given input type you can pick the controller that passes the most rungs for the least cost.
4. **Board or host.** The same impedance law runs on the servo board (stiffness and damping sent to moteus), on the host as a torque, or split (host spring, board damper), and the ladder shows what each costs.
5. **A functional core.** numpy and robot_msgs only: `controller.tick(state, dt)` runs in the caller's thread, in its own, on a twin or on the rack.

```python
from robot_controllers import controller

jtc = controller("joint_trajectory_controller").build(trajectory)   # a robot_msgs JointTrajectory
command, defines = jtc.tick(joint_state, dt)                         # every tick, any thread
```

The joint trajectory controller takes its next trajectory ahead of time: `submit(trajectory, at_s=...)` gives it a start
time on the running trajectory's clock, and the switch happens exactly then, whichever tick notices. The answer is data,
never an exception.

```python
start = jtc.predicted_state(jtc.clock_s + 0.25)                      # where it will be commanding in 0.25 s
answer = jtc.submit(next_trajectory, at_s=jtc.clock_s + 0.25, name="lift")
answer.accepted, answer.reason                                       # e.g. (False, "discontinuous_position")
jtc.status, jtc.active_name, jtc.pending, jtc.drain_events()         # what the layer above reads
```

Config switches, all off by default: `continuity_tol_rad` / `continuity_tol_rad_s` (refuse a start that is off what the
controller will be commanding at `at_s`), `start_tolerance_rad` (refuse a start that is off the measured state) and
`blend_s` (cross-fade into the new trajectory). Details: `docs/CONTRACT.md`, amendment 8.

A submit can also carry its own path tolerance per phase, as ros2_control's per-goal path tolerance:
`submit(grasp, path_tolerance=[ToleranceWindow(start_s=1.2, end_s=1.8, tolerance_rad=None)])` (from
`robot_controllers.controllers.joint_trajectory`) checks nothing during the grasp and the config's `path_tolerance_rad`
elsewhere, on the submitted trajectory's own clock; a window may tighten a phase too.

A trajectory can also carry its own stiffness, damping and torque cap per sample: a robot_msgs
`CompliantJointTrajectory`. `compliant_trajectory_controller` is the joint trajectory controller's law on its plain
path (`nominal()`), with those columns in every command; a plain trajectory gets the JTC's commands exactly.

```python
soft = controller("compliant_trajectory_controller").build(
    CompliantJointTrajectory(trajectory=trajectory, stiffness=stiffness, damping=damping, max_effort=caps)
)
```

`robot-controllers touch` runs the five-bar touch ladder (amendment 9): the JTC as deployed beside two softened
controllers touching a belt, an item 20 mm early and a post, at 10-340 mm/s on three belt stiffnesses, with and without
the contact watch, and writes `results/touch/results.json`: first hit and press force, each gearbox's load against its
rating, and the safe touch speed per controller.

Is the C++ controller the Python one, to the last bit? Wrap either in the call log: a proxy that writes one line per call
made from outside (inputs and answer, every float as `float.hex()`, the readable state after it), so the same Python
writes both logs. Two runs are the same when their logs are byte-identical apart from `#` comment lines; the first
difference says whether the controller answered differently or the inputs already differed.

```python
from robot_controllers.controllers.call_log import logged

with logged(controller, "python.log") as jtc: run(jtc)               # use the proxy wherever the controller was used
# python -m robot_controllers.controllers.call_log compare python.log cpp.log     exit 0 = same, 1 = different
```

### Python or C++: one line

Both joint trajectory controllers have a C++ twin, and a stack picks the language with one line through
`robot_msgs.language`. You ask for the Python reference; the line builds the twin when C++ counts here (a row in
`robot-sdk.toml`, a parity test naming both sides, and `cpp_available()` answering `""`), else the Python, and says why.

```python
from robot_msgs.language import Language

LANGUAGE = "cpp"                                         # or "python", or {"*": "cpp", "branching": "python"}
language = Language.of(LANGUAGE)
jtc = language.build("jtc", JointTrajectoryController, trajectory, config)
branching = language.build("branching", BranchingJointTrajectoryController, trajectory, config)
print(language.report())
```

With `{"*": "cpp", "branching": "python"}` the report reads (paths shortened):

```
language: asked cpp; 1 of 2 parts ran C++
  jtc        asked cpp     ran cpp     robot_controllers.controllers.joint_trajectory_cpp:JointTrajectoryControllerCpp  (C++ counts: ... held equal by test_cpp_parity.py)
  branching  asked python  ran python  robot_controllers.controllers.branching_jtc:BranchingJointTrajectoryController  (branching="python" on the line)
```

With no C++ compiler, a compile that fails, or more than 64 joints, the Python runs and the row carries that sentence;
`Language("cpp", strict=True)` refuses to start instead. The proof that the two languages are the same is the call
log above: one seeded run per language, and `compare` finds the two logs identical (`tests/test_language_rows.py`).

### Bring-up: hold a pose, and stay where you are left

Two controllers for a homed, calibrated joint, both PD + feed-forward only (no integrator) and both built from a
`JointState`. The hold sends the pose, zero velocity and the weight a model says the joint carries there; gravity
compensation carries the weight at the measured pose and lets a hand move the pose.

```python
from robot_controllers.controllers.joint_hold import JointHoldConfig, JointHoldController
from robot_controllers.controllers.gravity_compensation import GravityCompensationConfig, GravityCompensationController

hold = JointHoldController(pose, JointHoldConfig(feedforward=gravity, stiffness_nm_rad=700.0, damping_nm_s_rad=17.2))
weightless = GravityCompensationController(pose, GravityCompensationConfig(feedforward=gravity))
command, defines = hold.tick(joint_state, dt)                        # gravity(q, qd, qdd) -> tau, a pure function
weightless.diagnostics()["gravity_residual_nm.can11"]                # what the model is missing at this pose, N·m
```

On the 1-DOF pendulum twin (`robot-controllers bringup`, ledger `results/bringup_pendulum/results.json`): the hold
stays within 0.05° at 45° and 90° (0.08° with the gravity term 10 % wrong, 0.26° and red with the feed-forward
zeroed); gravity compensation drifts 0.003° after a hand lets go, the result of the black box it was promoted from.
Twin results: neither has run on hardware. Details: `docs/CONTRACT.md`, amendment 15.

### Move from A to B: calibrated vs nominal

The same A-to-B tour (moves of 10 to 40° within ±20° of the bottom, each followed by a 1 s hold) at 25, 50 and 100 %
of the joint's limits, PD + feed-forward, no integrator, under CAN 11's configured 4.0 N·m board cap. Only the
feed-forward model differs: the nominal parts-derived description, or the calibrated one, a real sim2real
`CalibrationRecord` of the twin's truth written to and read back from a `calibration/` folder.

```python
from robot_controllers.bench.a_to_b import move_limits, nominal_params, run_a_to_b
from robot_controllers.bench.calibration_record import calibrated_params, twin_calibration_record

calibrated = calibrated_params(twin_calibration_record())     # sim2real read_state(...).params(nominal)
row = run_a_to_b(1.0, feedforward_params=calibrated, limits=move_limits(calibrated), variant="calibrated")
```

On the twin (`robot-controllers a-to-b`, ledger `results/a_to_b_pendulum/results.json`): calibrated tracks within
0.010 / 0.021 / 0.048° (p95) and lands within 0.008° at 25 / 50 / 100 %; nominal tracks 0.097 / 0.101 / 0.121° and
parks 0.088° short, failing the 0.075° / 0.03° bounds at every speed; zeroed feed-forward is red. Planned on the
nominal description alone, the moves would ask the true joint for 5.0 N·m, over the cap. Holding horizontal needs
4.25 N·m on the twin (4.66 on the rig), so no move goes through horizontal under the 4.0 N·m cap. Twin results only.
Plots: `docs/plot_a_to_b_pendulum.py --out DIR`. Details: `docs/CONTRACT.md`, amendment 16.

## API

What v0.2 promises: the names below, with the behaviour on each line. Proved by [the release gate](#release-gate).
Everything in **Core** needs numpy and robot_msgs only; **Bench** needs the `bench` extra (MuJoCo).

**Core: feed-forward and feedback as pure functions (`robot_controllers.models`)**
- `PD(kp_nm_rad, kd_nm_s_rad)`: `tau = kp·(q_ref − q) + kd·(qd_ref − qd)`, one value or one per joint; `gains(q_ref)`
  says the gains a board can close; negative gains are refused.
- `InertiaScaledPD(bandwidth_hz, damping_ratio, mass_matrix)`: the mass matrix times a bandwidth and damping demand;
  `gains(q_ref)` is its diagonal part.
- A feed-forward model is any pure function `ff(q, qd, qdd) -> tau` (`FeedforwardModel`); `ZERO_FEEDFORWARD` is one.
- `has_gains(feedback)`: whether a feedback can run on the board (`BoardFeedback`) or only on the host (`FeedbackModel`).
- `Layout(feedforward_at, feedback_at, lookahead_s, interpolation)`: where each model runs; `.name`; `.check(ff, fb)`
  refuses a placement the models cannot take.
- `ModelError(scale, seed, friction_scale)`: a model wrong by a known amount (`link_factors`, `friction_factor`).

**Core: controllers**
- `LayoutController(trajectory, LayoutConfig(feedforward, feedback, layout))`
  (`robot_controllers.controllers.layout`): follows a `JointTrajectory` with the two models where the layout puts them.
- `controller(name)` (`robot_controllers`): the registry; `controller("joint_hold_controller")` and
  `controller("gravity_compensation_controller")` build from a `JointState`, are one box (`JointState → ServoCommand`)
  and are `Controller`s (`tick(state, dt) -> (ServoCommand, defines)`, a `status`).
- `hold_command(joint_names, pose_rad, config)` (`robot_controllers.controllers.joint_hold`): the hold's pure
  function: the pose, zero velocity, the model's weight at the pose, the configured gains.
- `JointHoldController(pose, JointHoldConfig(feedforward, stiffness_nm_rad, damping_nm_s_rad, max_effort_nm))`: the
  same PD + feed-forward command every tick; no integrator.
- `gravity_compensation_tick(memory, q, qd, dt, joint_names, config) -> (GravityCompensationMemory, ServoCommand)`
  (`robot_controllers.controllers.gravity_compensation`): the law, a pure function.
- `GravityCompensationController(joints, GravityCompensationConfig(feedforward, stiffness_nm_rad, damping_nm_s_rad,
  band_rad, moving_rad_s, still_rad_s, still_for_s, max_effort_nm))`: stays where it is left; `diagnostics()` reports
  `gravity_residual_nm.<joint>`.
- `robot_controllers.__version__`; importing the core never imports MuJoCo, wandb or matplotlib.

**Bench: the pendulum twin and the bring-up checks (`robot_controllers.bench`)**
- `pendulum_feedforward(terms, model_error)` (`bench.pendulum`): the rig's identified model (`gravity`, `rigid_body`,
  `rigid_body_coulomb`) in physical output N·m (identified in board torque × `IDENTIFIED_KT_SCALE` 1.04), wrong by
  `model_error`.
- `JointFeedforward`, `servo_feedforward(rung, ...)`, `to_board_torque(command, kt_scale)` (`robot_controllers.models`):
  a feed-forward in robot_models' parameters, one filled straight from a bound robot_models servo rung, and the driver
  edge that converts physical N·m to the board's torque.
- `pendulum_torque_cap_nm()`, `pendulum_rated_torque_nm()`, `pendulum_hold_feedback()` (`bench.pendulum`): the cap and
  the continuous rating from the parts' datasheets; the hold's `PD(700, 17.2)`.
- `run_pendulum_hold()` (`bench.bringup`): the hold rung; 0°, 45° and 90° held within 0.1°.
- `run_pendulum_hold(model_error=ModelError(0.10, seed))`: within 0.5° with the gravity term 10 % wrong, either sign.
- `run_pendulum_hold(hold_feedforward=None)`: the mutant; red at 45° and 90°.
- `run_pendulum_guide(case)` over `GUIDE_CASES` (`bench.bringup`): gravity compensation under a scripted hand; drift
  under 0.5° and equal to `BOX_RECORD`, the source box's recorded result.

**Bench: point-to-point on calibrated vs nominal parameters (v0.2; `bench.a_to_b`, `bench.calibration_record`)**
- `nominal_params()`, `twin_truth_values()` (`bench.a_to_b`): the parts-derived description and the twin's hidden
  truth, as `"can11_hinge.<name>" -> SI value` in sim2real's record vocabulary.
- `ParamsFeedforward.from_params(params)`: the board-torque feed-forward of one parameter set (gravity, inertia,
  friction, kt scale), a pure function.
- `move_limits(params)` and `MoveLimits.at(fraction)`; `plan_tour(limits, fraction)`, `a_to_b_move(q0, q1, duration)`,
  `move_jerk(trajectory)`: minimum-jerk moves inside the joint's velocity / acceleration / jerk limits at every speed.
- `twin_calibration_record()`, `calibrated_params(record)` (`bench.calibration_record`): a real sim2real
  `CalibrationRecord`, written and read back by sim2real's reader; a record for another description is refused.
  sim2real is test-only: importing these modules never imports it.
- `run_a_to_b(fraction, feedforward_params, limits, variant)` + `judge_row(row)`: calibrated within 0.075° (p95) and
  0.03° settle at 25 / 50 / 100 %; nominal fails at 100 %; `feedforward_params=None` is the mutant, red; never at the cap.
- `write_a_to_b_ledger(calibrated_params, record, path)`: a `robot-controllers/a-to-b-1` document;
  `robot-controllers a-to-b [--out PATH]` from the shell, exit 0 when every check is green.

**The ledger and the command**
- `write_bringup_ledger(path)` (`bench.bringup`): runs every bring-up check and writes a
  `robot-controllers/bringup-1` document.
- `robot-controllers bringup [--out PATH]`: the same from the shell; exit 0 when every check is green.
- The committed ledgers: `results/bringup_pendulum/results.json` (`bringup-1`, written from committed code, every check
  green), `results/a_to_b_pendulum/results.json` (`a-to-b-1`, the same) and `results/<box-slug>/results.json` (`robot-controllers/results-1`: `generated`, `rungs`, `controllers`,
  `results`, `summary`).

**Not promised in v0.2** (they work and are tested, but are still moving): `JointTrajectoryController` and its
`submit` / tolerance-window / dwell-exit surface, the branching JTC, the C++ twins and the language line, the
compliant trajectory and Cartesian admittance controllers, joint impedance, the rung ladder and the touch / study /
grade / layouts benches and their ledgers' inner fields, `recommend()`, the call log, W&B logging and the website.

## Release gate

`tests/test_api.py` holds one test per promise in [API](#api), with public imports only, no network and no device
(the bench promises run on the package's own MuJoCo pendulum twin).

| promise | test (`tests/test_api.py::…`) |
|---|---|
| `PD` is kp·error + kd·rate and says its gains | `test_pd_is_kp_times_error_plus_kd_times_rate_and_says_its_gains` |
| `InertiaScaledPD` is the mass matrix times a demand | `test_inertia_scaled_pd_is_the_mass_matrix_times_a_bandwidth_and_damping_demand` |
| a feed-forward is any pure function; `ZERO_FEEDFORWARD` | `test_a_feedforward_is_any_pure_function_of_q_qd_qdd_and_zero_feedforward_is_one` |
| `has_gains` separates board from host feedback | `test_has_gains_says_whether_a_feedback_can_run_on_the_board` |
| `Layout` names placements and refuses invalid ones | `test_layout_names_where_each_model_runs_and_refuses_a_placement_the_models_cannot_take` |
| `ModelError` is a known wrongness | `test_model_error_makes_a_model_wrong_by_a_known_amount` |
| `LayoutController` puts the models where the layout says | `test_layout_controller_follows_a_trajectory_with_the_models_where_the_layout_puts_them` |
| `controller(name)` builds both bring-up controllers | `test_controller_by_name_builds_the_bring_up_controllers_from_a_joint_state` |
| `hold_command` is the hold's pure function | `test_hold_command_is_the_pose_zero_velocity_the_models_weight_and_the_configured_gains` |
| `JointHoldController`: same command every tick, no integrator | `test_joint_hold_controller_sends_the_same_pd_plus_feedforward_command_every_tick_no_integrator` |
| `gravity_compensation_tick` is pure | `test_gravity_compensation_tick_is_a_pure_function_from_memory_and_state_to_memory_and_command` |
| `GravityCompensationController` stays where it is left | `test_gravity_compensation_controller_stays_where_it_is_left_and_reports_what_the_model_misses` |
| `pendulum_feedforward` and its model error | `test_pendulum_feedforward_is_the_identified_model_and_model_error_scales_it` |
| feed-forwards are physical N·m; the kt belief is at the driver edge | `test_the_driver_edge_tells_the_board_exactly_what_it_was_told_before` |
| a bound robot_models rung fills the feed-forward slot | `test_a_robot_models_rung_bound_with_the_identified_parameters_is_the_pendulum_feedforward` |
| datasheet vs identified pendulum (gravity within 10 %; full match xfail: inertia, friction) | `test_a_datasheet_feedforward_shares_the_identified_gravity_in_physical_units` |
| the datasheet torque cap and the hold PD | `test_pendulum_torque_cap_is_the_datasheets_and_the_hold_gains_are_a_plain_pd` |
| the hold rung: within 0.1° | `test_run_pendulum_hold_holds_0_45_and_90_degrees_within_a_tenth_of_a_degree` |
| gravity 10 % wrong: within 0.5° | `test_run_pendulum_hold_with_gravity_10_percent_wrong_stays_within_half_a_degree` |
| feed-forward zeroed: red | `test_run_pendulum_hold_goes_red_with_the_feed_forward_zeroed` |
| the guided cases reproduce the source box | `test_run_pendulum_guide_replays_the_source_boxs_cases_and_the_joint_stays_where_it_is_left` |
| `write_bringup_ledger` writes a green `bringup-1` | `test_write_bringup_ledger_writes_a_bringup_1_document_with_every_check_green` |
| `robot-controllers bringup` exits 0 | `test_robot_controllers_bringup_command_rewrites_the_ledger_and_exits_zero` |
| nominal and truth parameter sets | `test_nominal_params_are_the_parts_derived_description_and_twin_truth_values_the_hidden_plant` |
| `ParamsFeedforward` is physical torque (kt_scale is the edge's) | `test_params_feedforward_is_the_physical_torque_of_one_parameter_set` |
| moves inside the joint's limits at every speed | `test_move_limits_and_the_planned_moves_stay_inside_the_joints_limits_at_every_speed` |
| a real sim2real record, read back; stale refused | `test_calibrated_params_read_a_real_sim2real_record_back_and_refuse_a_stale_one` |
| calibrated accurate at every speed, nominal fails at 100 % | `test_run_a_to_b_calibrated_is_accurate_at_every_speed_and_nominal_fails_at_the_top_speed` |
| a-to-b with feed-forward zeroed: red | `test_run_a_to_b_goes_red_with_the_feed_forward_zeroed` |
| `write_a_to_b_ledger` writes a green `a-to-b-1` | `test_write_a_to_b_ledger_writes_an_a_to_b_1_document_with_every_check_green` |
| `robot-controllers a-to-b` exits 0 | `test_robot_controllers_a_to_b_command_rewrites_the_ledger_and_exits_zero` |
| sim2real is test-only | `test_sim2real_is_test_only_the_a_to_b_modules_import_without_it` |
| the committed ledgers carry schema and provenance | `test_the_committed_ledgers_carry_their_schema_and_their_provenance` |
| `__version__` is the pyproject's | `test_the_version_is_the_pyprojects` |
| the core imports numpy and robot_msgs only | `test_the_core_imports_numpy_and_robot_msgs_only` |

Gate: 32 tests. The rulers written before each build stay beside it: `tests/test_bringup_pendulum_hold.py`
(18), `tests/test_gravity_compensation.py` (19) and `tests/test_a_to_b_pendulum.py` (31). The a-to-b tests read sim2real's
record contract from an installed `sim2real`, else from commit 130af5b of the clone at `$SIM2REAL_REPO` (default
`/home/bam/sim2real`). Full suite: 1925 passed, 17 skipped (about 4 min; the C++ parity tests need a
C++17 compiler, and on a machine whose `/archive` is read-only set `CALL_LOG_TEST_SCRATCH` to a writable folder). Rerun:

```bash
env -u VIRTUAL_ENV uv run --isolated --frozen --directory /home/bam/robot_controllers --extra test pytest -q
```

See `docs/CONTRACT.md` for the build contract and `results/` for the latest ladder results.
