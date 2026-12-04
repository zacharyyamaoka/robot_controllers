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

See `docs/CONTRACT.md` for the build contract and `results/` for the latest ladder results.
