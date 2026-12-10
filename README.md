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

## API

What v0.1 promises: the names below, with the behaviour on each line. Proved by [the release gate](#release-gate).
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
  `rigid_body_coulomb`), wrong by `model_error`.
- `pendulum_torque_cap_nm()`, `pendulum_rated_torque_nm()`, `pendulum_hold_feedback()` (`bench.pendulum`): the cap and
  the continuous rating from the parts' datasheets; the hold's `PD(700, 17.2)`.
- `run_pendulum_hold()` (`bench.bringup`): the hold rung; 0°, 45° and 90° held within 0.1°.
- `run_pendulum_hold(model_error=ModelError(0.10, seed))`: within 0.5° with the gravity term 10 % wrong, either sign.
- `run_pendulum_hold(hold_feedforward=None)`: the mutant; red at 45° and 90°.
- `run_pendulum_guide(case)` over `GUIDE_CASES` (`bench.bringup`): gravity compensation under a scripted hand; drift
  under 0.5° and equal to `BOX_RECORD`, the source box's recorded result.

**The ledger and the command**
- `write_bringup_ledger(path)` (`bench.bringup`): runs every bring-up check and writes a
  `robot-controllers/bringup-1` document.
- `robot-controllers bringup [--out PATH]`: the same from the shell; exit 0 when every check is green.
- The committed ledgers: `results/bringup_pendulum/results.json` (`bringup-1`, written from committed code, every check
  green) and `results/<box-slug>/results.json` (`robot-controllers/results-1`: `generated`, `rungs`, `controllers`,
  `results`, `summary`).

**Not promised in v0.1** (they work and are tested, but are still moving): `JointTrajectoryController` and its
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
| the datasheet torque cap and the hold PD | `test_pendulum_torque_cap_is_the_datasheets_and_the_hold_gains_are_a_plain_pd` |
| the hold rung: within 0.1° | `test_run_pendulum_hold_holds_0_45_and_90_degrees_within_a_tenth_of_a_degree` |
| gravity 10 % wrong: within 0.5° | `test_run_pendulum_hold_with_gravity_10_percent_wrong_stays_within_half_a_degree` |
| feed-forward zeroed: red | `test_run_pendulum_hold_goes_red_with_the_feed_forward_zeroed` |
| the guided cases reproduce the source box | `test_run_pendulum_guide_replays_the_source_boxs_cases_and_the_joint_stays_where_it_is_left` |
| `write_bringup_ledger` writes a green `bringup-1` | `test_write_bringup_ledger_writes_a_bringup_1_document_with_every_check_green` |
| `robot-controllers bringup` exits 0 | `test_robot_controllers_bringup_command_rewrites_the_ledger_and_exits_zero` |
| the committed ledgers carry schema and provenance | `test_the_committed_ledgers_carry_their_schema_and_their_provenance` |
| `__version__` is the pyproject's | `test_the_version_is_the_pyprojects` |
| the core imports numpy and robot_msgs only | `test_the_core_imports_numpy_and_robot_msgs_only` |

Gate: 23 tests (about 80 s). The two rulers written before the build stay beside it: `tests/test_bringup_pendulum_hold.py`
(18) and `tests/test_gravity_compensation.py` (19). Full suite: 1885 passed, 17 skipped (about 10 min; the C++ parity tests need a
C++17 compiler, and on a machine whose `/archive` is read-only set `CALL_LOG_TEST_SCRATCH` to a writable folder). Rerun:

```bash
env -u VIRTUAL_ENV uv run --isolated --frozen --directory /home/bam/robot_controllers --extra test pytest -q
```

See `docs/CONTRACT.md` for the build contract and `results/` for the latest ladder results.
