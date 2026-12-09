# Joint accuracy recipe: a joint that parks off target or trips its tracking guard

Written 2026-12-09 from two cases: the 1-DOF pendulum (rack CAN 11, Nov 30) and the five-bar pilot arm's J1 (pan, arm CAN 11)
and W1 (first wrist, CAN 14), Dec 8-9. Code: `robot_controllers.joint_accuracy` (`park_signature`, the 1-DOF twin `JointTruth` +
`BoardLoop`, `replay_commands`, the fits). Sim-truth test and real fixtures: `tests/test_joint_accuracy_sim_truth.py`,
`tests/fixtures/joint_accuracy_1209/`.

**The one rule: measure the signature before you touch a gain.** The pendulum's fix was a bigger integrator. J1's and W1's
failures looked the same from a distance ("parks short", "sticks then jumps"), but neither was friction against an integrator.
J1 had a feed-forward read in the wrong frame. W1 had a feed-forward lurch. A gain change would have hidden both.

## 1. Measure (read-only, from the logs you already have)

For each move, take the **park error** (measured - target, at the moment the gate reads it, for example the hover) and the
**travel sign** of that move. Use at least 10 wide moves in each direction. Also read:

- the board's configured gains (`servo.pid_position.kp / kd / ki / ilimit`) and the per-command scales actually sent
  (`kp_scale / kd_scale / ilimit_scale`). The per-command `ilimit_scale` wins: 0 means no integrator, whatever is flashed.
- the integrator's state at the stall, if the board reports it. Is it pinned at +-ilimit?
- the torque and current at the stall, against the cap (`max_current_A` x Kt; on W1 the log gives ~0.53 N.m/A).
- the feed-forward that was sent on each tick, and the frame it was computed in.

Then run `park_signature(errors, travel_signs, kp_nm_rad=...)`:

| signature | what it looks like | what it is | the lever |
|---|---|---|---|
| **bias** | every park off the **same way**, whichever side it came from (`|bias| > band`) | a constant torque nobody commands: a wrong FF (frame, sign, amplitude), a cable spring, gravity not modelled, **or an integrator pinned at `ilimit`** | find the torque (`bias_nm = bias x kp`) and remove it at its source: fix the FF; if the integrator is pinned, raise `ilimit` above the bias |
| **friction** | short **along the travel**: + moves end -, - moves end + | Coulomb dead band of a PD joint, `|e| <= F_c / kp` | raise kp (the dead band scales as 1/kp), or add an integrator **if that joint may have one**, or Coulomb FF |
| **on_target** | `|bias| + band` under the line | nothing to fix here | stop |
| step / lurch (tracking trip mid-move) | lag, then an overshoot within one or two ticks, often right where the FF changes fast | FF lurch, current cap, or stick-slip (static > kinetic) | replay the logged commands through the twin (`replay_commands`). Fit inertia, Coulomb, breakaway and load, and see which one reproduces the lurch |

Worked numbers (fixture `j1_wide_pan_parks.json`):

- **J1, 12-08 16-20Z (bug):** + travel +0.322 deg, - travel +0.420 deg. That is a bias of +0.371 deg = 2.88 N.m at kp 445.6 N.m/rad,
  with a band of only 0.049 deg. 92.5 % of 80 hovers were over 0.25 deg. Bias, not friction.
- **J1, after the fix (1093 hovers):** + travel -0.121, - travel +0.018. The bias is -0.051 deg and the band 0.069 deg
  (0.42 N.m). That is friction, and it is under the line: 0.5 % over 0.25 deg.

## 2. Reproduce it in the twin, with a hidden truth first

1. **Prove the diagnosis on a hidden truth.** Simulate parks from a joint whose friction and error you pick at random and hide,
   then recover them from the park errors alone. Recover the bias first. A bias squeezes the band on one side, so fit the
   friction in a twin that carries the same bias (`fit_coulomb_from_parks`). The bisection matches the band, because the band
   times kp is only a lower bound on F_c.
2. **Fit the real joint** from the real parks or the real command log. For J1 that gave F_c = 0.47 N.m from the post-fix
   band (j1_gains' own estimate is 0.3-0.7).
3. **Reproduce the real failure** in the twin before trying any fix. J1's twin with the FF one rotor turn off and the bug-era
   gains parks at +0.376 deg; the real arm parked at +0.371.
4. **Apply the fix in the twin** and check it against the done line, at the old gains and at today's.

## 3. Change, in this order (stop at the first that meets the line)

1. **Remove the bias at its source.** Fix the FF frame, sign or model. Never tune around it, because a gain change only
   divides a bias by kp.
2. **If an integrator is allowed and it is pinned, raise `ilimit` above the bias torque.** This is the pendulum fix:
   ilimit 0.5 -> 1.0. With kp 400 -> 800 and kd 8 -> 12, the worst stop went from 1.6 mm to 0.15 mm. **Not on the pilot arm:
   Zach, 2026-11-14, "J1 SHOULD NOT use an integral term. WE ONLY WANT PD controllers".** Every arm command sends
   `ilimit_scale` 0. On J1, any ki or ilimit change also has to go slow-first because of its 114 Hz limit-cycle history.
3. **Friction band too wide: raise kp**, ringing permitting. J1 is capped by the 114 Hz park ring (x14 -> x10.86 on 12-08).
   Re-check the ring metric after any kp change. Coulomb FF is the alternative when kp can't rise.
4. **Lurch or step trips: take the lurch out of the command** (smooth or drop the dynamic FF term) before adding current or
   stiffness.

Each change is one variable at a time, slow before fast, with the before/after signature on the same pans.

## 4. Done line

- The park signature reads `on_target` against the task's line, on at least 10 wide moves each way. For J1 at the hover the
  line is 0.25 deg (~2.0 mm at 0.45 m): no more than 1 in 10 hovers refused.
- No tracking trips of the step kind in 10 cycles at flight speed (for W1, 12-09).
- The twin carries the fitted parameters and the committed test reproduces the old failure and passes with the fix.

## 5. Evidence

| case | signature | cause | change | result |
|---|---|---|---|---|
| Pendulum (rack CAN 11), 11-30 | stop misses one-sided, integrator pinned at 0.5 N.m | bias > ilimit | kp 400->800, kd 8->12, **ilimit 0.5->1.0** (ki 16000 kept) | worst stop 1.61 -> 0.149 mm, 572 runs over 10 rungs, 0 faults (`trajectory_tracking_agent/feedback/2026-11-30-can11-ladder-v2-results.md`) |
| J1 (arm CAN 11), 12-08 | **bias** +0.37 deg in both directions, band 0.05 deg | gravity FF read in a board frame one rotor turn (36 deg) off after the 14:57Z re-home | read the FF in one frame (bam_ws `cdb093fbf`, box pin next88, by the "Robot pick rate optimization" session) | hover lateral gate: 46 of 106 unmet (12-08 16-20Z) -> 0 of ~1860 (12-08 20Z - 12-09 14Z). Over 0.25 deg: 92.5 % -> 0.5 % |
| W1 (CAN 14), 12-08 | step trips (+0.86-1.10 deg in one tick, line 0.7) at 2 A | the dynamic FF stepping 0.29 -> 0.74 N.m during the move; the fit puts breakaway at 0 (0.84 N.m stiction fits >4x worse) | `BAM_PICK_W1_FF_DYNAMIC=off`, boards 2 A -> 4 A (box) | twin peak 0.63-0.67 deg with the lurch, 0.22 deg held. Real, 12-09 since next103 (line now 1.2 deg): 14 W1 trips in 1275 cycles, 1 of the step kind (102725Z) and 13 on absolute error at the first grasp; the rig owner counts 0 in 235 cycles touching nothing, so these are contact, a different failure |
