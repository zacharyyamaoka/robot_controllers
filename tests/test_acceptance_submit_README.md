# JTC contract v2 acceptance tests — the ruler (written 2026-12-02, before the implementation)

Read-only to the builder: a test it cannot pass is reported FAIL, never edited. Stock reference: ros2_control
joint_trajectory_controller, trajectory replacement —
<https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html>.

## Open details, decided

| Item | Choice | Source |
|---|---|---|
| J1 `Submission` home | `robot_controllers.controllers.joint_trajectory.Submission`; `reason == ""` when accepted; `at_s` echoes the request; `replaced == ""` when nothing was pending | the contract's field list; branching_jtc's names live in the same package |
| J1 past `at_s` | `at_s < clock_s` is refused `in_the_past` (whole new trajectory refused, not trimmed) | stock refuses a trajectory whose points are all in the past; branching_jtc `splice` refuses a past at_s |
| J1 bad input | `None`, a non-trajectory, or other/fewer joint names -> `bad_trajectory`, never an exception | contract ("never raises") |
| J1 one slot | a later accepted submit replaces the pending one; `replaced` and a `replaced` event name the dropped one; a refused submit leaves the slot alone | contract; stock keeps only one merged future |
| J1/J2 clock after a switch | `clock_s` becomes the new trajectory's clock (`old clock - at_s`), so later `at_s` values are on the new active axis | branching_jtc `_Segment.clock = late_s`; stock time_from_start counts from the new start |
| J1 `at_s` past the end | accepted; the end sample is held at rest until `at_s`, then the switch is time-exact | stock: "a joint in hold mode keeps holding its position between now and the start time" |
| J1 `at_s=None` | the next tick, sampling the new trajectory at t = 0; bit-for-bit `replace_input` when no check is on | contract J1/J8; `TrajectoryClock` |
| J2 crossing | the tick whose clock >= at_s (1e-9 round-off allowance, as branching_jtc `CROSSING_TOLERANCE_S`) | branching_jtc |
| J3 tolerance comparison | accept when `error <= tol`, per joint, scalar broadcast or one per joint in the trajectory's order; negative -> `ValueError` at config time | branching_jtc `_check_starts_at`; existing `normalize_per_joint` |
| J3 `start_tolerance_rad` | checked only when `measured=` is given (joints selected by name); None config = never checked | prior art: MoveIt `allowed_start_tolerance` (ros2's JTC has no such check) |
| J3 refusal precedence | `aborted` wins over every other reason after an abort; the rest are tested only one at a time | contract J8 |
| J3 continuity with `at_s=None` | NOT pinned (the next tick's clock is unknown at submit time) | — |
| J4 return form | a 3-tuple `(positions, velocities, accelerations)` or an object with `.position/.velocity/.acceleration` (both accepted) | contract "-> positions, velocities, accelerations"; robot_msgs `JointState` has no acceleration |
| J4 acceleration | the trajectory's accelerations if given, else the slope of its velocities, 0 past the end — bit-for-bit branching's `predicted_accel` | branching_jtc (J9: one implementation) |
| J4 with a pending one | after the pending switch time it follows the pending trajectory, sampled at `at_s - pending.at_s` | contract J4; stock merges the new trajectory into the current one |
| J5 weight | `w(s) = 10s^3 - 15s^4 + 6s^5`, `s = tau / blend_s` clamped to [0, 1]; `q = (1-w) q_old + w q_new`; `v = (1-w) v_old + w v_new + (dw/dtau)(q_new - q_old)` | contract "C2 smoothstep"; velocity = d/dt of the position command |
| J5 old side | the old trajectory continues on its own clock (`at_s + tau`), holding its end sample at rest past its end | contract J5 |
| J5 scope | only `submit` blends; `replace_input` stays the hard switch even with `blend_s > 0` | contract J7 ("replace_input is unchanged") |
| J5 continuous starts | NOT pinned with `blend_s > 0` (only starts away from the commanded state are) | — |
| J6 events | frozen dataclasses with at least `kind` (activated / replaced / refused / done / aborted) and `name`; `activated` names the new active, `replaced` the dropped pending, `refused` the refused submit | contract J6; branching `ControllerEvent` shape |
| J6 `pending` | `(name, at_s)` tuple or `None` | contract |
| J6 `time_remaining_s` | `max(active end - clock_s, 0)` of the active trajectory (pending ignored) | contract "time remaining" of the active one |
| J6 `idle` | not tested: the plain JTC cannot be built without a trajectory today | contract ("if supported today") |
| J6/J8 `done` while a later `at_s` is pending past the end | NOT pinned | — |
| J8 after an abort | `submit(at_s=...)` -> `aborted`; `submit(at_s=None)` accepted, runs from t = 0 next tick, status running | contract J8; stock takes a new goal after an abort |
| J9 "one implementation" | observable: submit and splice refuse at the same boundary, give bit-identical predictions and bit-identical commands over a switch; at most one module under `controllers/` compares against a continuity tolerance | contract J9 |
| J7 golden | sha256 digests of 400 jittered ticks (a replace_input, a path-tolerance abort) recorded from e078b8d before the build | contract J7 |
| J10 | `## Amendment 8` heading contains `2026-12-02`; the three quotes verbatim; `submit(` named; "not" within 300 characters of "C++"; README contains `submit(` | contract J10 |
