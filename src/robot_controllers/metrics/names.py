"""The metric catalogue: every number a rung reports, its unit, family and which way is better.

These names are the contract between the metrics (which compute them), the rungs (whose gates and objectives
name them), the W&B projects (summary keys, the same in every box) and the site (columns). Units live in the
key. Angles are shown in degrees (Zach, 2026-11-11); stored data elsewhere stays SI.

A metric that a run could not measure is `None` ("not measured"), never 0: a stepped sim has no wall-clock
jitter of its own, a free-space rung has no contact force.

Sources: the controller-metrics prior-art note (vault, 2026-11-11) rows 1-30; ros2_control's statistics names
(`execution_time`, `periodicity`); robot_msgs.compare's ErrorStats.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# WHY "decomposition" (amendment 3, 2026-11-20): how the commanded torque splits into feed-forward and
# feedback is its own question ("low feedback torque, where most of it is coming from feedforward terms",
# Zach 2026-11-11).
# WHY "collision" (amendment 5, §5.6): how soon and how hard a hard stop is felt is its own question ("perhaps if
# you want like to really optimize for less impact, or better collision detection", Zach 2026-11-20).
# WHY "gear" (amendment 9, §9.5): what the gearboxes carry is its own question ("we want to protect our gear boxes..
# so like what is the maximum force mabye the joints are feeling?", Zach 2026-12-02).
Family = Literal[
    "tracking", "contact", "disturbance", "replanning", "timing", "health", "decomposition", "cost",
    "sequence", "collision", "gear",
]
Better = Literal["lower", "higher", "none"]


@dataclass(frozen=True)
class MetricInfo:
    name: str
    unit: str  # display unit: "deg", "mm", "N", "ms", "us", "s", "%", "count", "bytes", ""
    family: Family
    better: Better
    description: str


def _m(name: str, unit: str, family: Family, better: Better, description: str) -> MetricInfo:
    return MetricInfo(name, unit, family, better, description)


METRICS: tuple[MetricInfo, ...] = (
    # tracking: reference = the rung's active input sampled on the intended schedule (so a slip is an error)
    _m("tracking_rms_deg", "deg", "tracking", "lower", "RMS joint position error over the run, worst joint."),
    _m("tracking_p95_deg", "deg", "tracking", "lower", "95th percentile |joint position error|, worst joint."),
    _m("tracking_max_deg", "deg", "tracking", "lower", "Largest |joint position error|, worst joint."),
    _m("tool_rms_mm", "mm", "tracking", "lower", "RMS tool position error against the reference's forward kinematics."),
    _m("tool_p95_mm", "mm", "tracking", "lower", "95th percentile tool position error."),
    _m("final_error_deg", "deg", "tracking", "lower", "|joint error| at the end of the run, worst joint."),
    _m("settle_time_s", "s", "tracking", "lower", "Time after the reference ends until every joint stays within 0.5 deg."),
    # amendment 4 (§4.3): how far behind the reference the arm runs, and a tool riding a point on the belt
    _m("tracking_lag_ms", "ms", "tracking", "none",
       "1000 x the shift that best lines the measured joints up with the reference (whole arm, signed: "
       "+ = the arm lags; metrics.lag.estimate_lag_s). None when no joint's reference moves 0.1 deg."),
    _m("sync_error_p95_mm", "mm", "tracking", "lower",
       "95th percentile of the tool's distance from the target point over the rung's sync window "
       "(sync rungs only)."),
    _m("sync_timing_ms", "ms", "tracking", "none",
       "1000 x mean over the sync window of (target x - tool x) / belt speed: signed, + = behind the item "
       "(sync rungs only)."),
    # contact (belt rungs; ISO/TS 15066's two phases)
    _m("touch_speed_m_s", "m/s", "contact", "none", "Tool speed normal to the belt at first contact (context, not a score)."),
    _m("contact_peak_n", "N", "contact", "lower", "Transient peak: largest normal force in the 30 ms after first touch."),
    _m("contact_max_n", "N", "contact", "lower", "Largest normal force at any time in the run."),
    _m("dwell_force_mean_n", "N", "contact", "none", "Quasi-static force: mean normal force over the dwell."),
    _m("dwell_force_std_n", "N", "contact", "lower", "Spread of the normal force over the dwell."),
    _m("dwell_force_error_n", "N", "contact", "lower", "|mean dwell force - the rung's target press force|."),
    _m("dwell_bounces", "count", "contact", "lower", "Times contact was lost during the dwell."),
    _m("dwell_contact_fraction", "%", "contact", "higher", "Share of the dwell spent in contact."),
    _m("dwell_slip_mm", "mm", "contact", "lower", "RMS tool error along the belt during the dwell (dragged by the belt)."),
    # disturbance (sideways push)
    _m("push_deflection_mm", "mm", "disturbance", "none", "Largest tool displacement during the push (softness, not a score)."),
    _m("push_recovery_s", "s", "disturbance", "lower", "Time after the push ends until the tool is back within 1 mm."),
    _m("push_overshoot_mm", "mm", "disturbance", "lower", "Largest tool displacement opposite the push after release."),
    # replanning
    _m("command_jump_max_deg", "deg", "replanning", "lower", "Largest change in commanded position between two ticks."),
    _m("torque_rate_max_nm_s", "N·m/s", "replanning", "lower", "Largest rate of change of motor torque."),
    _m("replan_settle_s", "s", "replanning", "lower", "Time after the last replan's trajectory ends to settle within 0.5 deg."),
    _m("replans_accepted", "count", "replanning", "higher", "Replans the controller took (a refusal counts 0)."),
    # timing (from the stamped log: sent times, state stamps)
    _m("period_jitter_p50_ms", "ms", "timing", "lower", "Median |actual period - nominal|."),
    _m("period_jitter_p99_ms", "ms", "timing", "lower", "99th percentile |actual period - nominal|."),
    _m("period_jitter_max_ms", "ms", "timing", "lower", "Largest |actual period - nominal|."),
    _m("missed_cycles", "count", "timing", "lower", "Sum over periods of max(0, round(period / nominal) - 1)."),
    _m("worst_stall_ms", "ms", "timing", "lower", "Longest gap between two sent commands."),
    _m("latency_p50_ms", "ms", "timing", "lower", "Median sensor-to-command latency: sent time - state sample stamp."),
    _m("latency_p99_ms", "ms", "timing", "lower", "99th percentile sensor-to-command latency."),
    _m("latency_max_ms", "ms", "timing", "lower", "Largest sensor-to-command latency."),
    _m("stale_replies", "count", "timing", "lower", "Ticks whose state seq did not advance (the same sample used twice)."),
    _m("schedule_slip_ms", "ms", "timing", "lower", "How late the controller's own clock ends vs the input's schedule."),
    _m("watchdog_trips", "count", "timing", "lower", "Times a board's command watchdog expired (moteus mode 11)."),
    # health
    _m("saturation_share", "%", "health", "lower", "Share of board samples with a joint at its torque cap."),
    _m("faults", "count", "health", "lower", "Board faults plus controller aborts."),
    _m("diverged", "count", "health", "lower", "1 if any command or state went non-finite or out of bounds, else 0."),
    _m("torque_rate_rms_nm_s", "N·m/s", "health", "lower",
       "RMS of d(applied torque)/dt over the board samples, worst joint (chatter, a host-rate law's steps)."),
    # decomposition (amendment 3): the applied torque split at the board into feed-forward and feedback, every
    # physics step. Feedback = the board's own PD term + the host feedback riding in the feed-forward field
    # (from the controller's last_split(); 0 for a controller without one). On a moteus the board term is
    # measured torque minus the sent feed-forward, so the names hold on the rack (below the torque cap).
    # WHY the arm's share in traj_compare's formula (§3.8): a run shows the same number in both tools, it
    # stays in 0-100 % when feedback opposes the feed-forward, and an idle joint's buzz cannot dominate it.
    _m("fb_share_pct", "%", "decomposition", "lower",
       "100 x sum |feedback| / (sum |feed-forward| + sum |feedback|) over every joint and board sample: "
       "the share of the torque feedback had to supply (traj_compare's fb_share, summed over the joints)."),
    _m("fb_share_lf_pct", "%", "decomposition", "lower",
       "fb_share_pct after a first-order 50 Hz low-pass of feed-forward and feedback per joint: what a "
       "better model could still take off (the encoder buzz is a floor beneath it)."),
    _m("fb_rms_nm", "N·m", "decomposition", "lower",
       "RMS of the board + host feedback torque, worst joint: what the feed-forward model left for "
       "feedback."),
    _m("ff_rms_nm", "N·m", "decomposition", "none",
       "RMS of the feed-forward torque the feed-forward model carried, worst joint (context)."),
    # cost
    _m("compute_us_p50", "us", "cost", "lower", "Median thread CPU time of one controller tick (single BLAS thread)."),
    _m("compute_us_p99", "us", "cost", "lower", "99th percentile thread CPU time of one controller tick."),
    _m("compute_us_max", "us", "cost", "lower", "Largest thread CPU time of one controller tick."),
    _m("command_fields", "count", "cost", "lower", "ServoCommand fields set per joint per tick (bus load proxy)."),
    _m("wire_bytes_per_tick", "bytes", "cost", "lower", "Estimated CAN-FD payload per tick for all joints (moteus registers)."),
    _m("host_rate_hz", "Hz", "cost", "lower", "The host loop rate this run used."),
    _m("plan_compute_ms_per_s", "ms/s", "cost", "lower",
       "Plan-time CPU (the controller's plan_compute_s) per second of trajectory it planned, ms "
       "(None = not reported)."),
    _m("host_duty_pct", "%", "cost", "lower",
       "compute_us_p50 x host rate / 10^4: the share of one host core the tick uses."),
    _m("wire_bytes_per_s", "bytes/s", "cost", "lower",
       "wire_bytes_per_tick x host rate: the bus load of the stream."),
    # sequence (JointCommandSequence box)
    _m("steps_done", "count", "sequence", "higher", "Steps that finished on their done-when."),
    _m("steps_total", "count", "sequence", "none", "Steps in the sequence."),
    _m("sequence_time_s", "s", "sequence", "lower", "Time until the sequence finished (done or aborted)."),
    _m("reached_error_deg", "deg", "sequence", "lower", "|target - position| when the last Reached fired, worst joint."),
    # collision (amendment 5, §5.6; the collision target only): the residual is the feedback torque (board PD term + host
    # feedback) per joint over its cap, low-passed at 50 Hz, max over joints; the threshold is 1.25 x the same config's
    # largest residual on the same scenario without the stop (metrics.collision)
    _m("collision_detect_ms", "ms", "collision", "lower",
       "First contact with the hard stop -> the first sample whose residual crosses the threshold. None = never "
       "detected (a fail)."),
    _m("collision_peak_nm", "N·m", "collision", "lower",
       "The stop's largest constraint torque from first contact until detection (the whole contact when never "
       "detected): the impact."),
    _m("collision_margin", "", "collision", "higher",
       "Largest residual during contact / the threshold: how clearly the stop stands out from free motion."),
    # the touch ladder (amendment 9, §9.5; metrics.touch): touch = the first plant sample in contact, F = |contact
    # force| (the magnitude: a post is struck sideways, its normal is horizontal)
    _m("first_hit_peak_n", "N", "contact", "lower",
       "Largest |contact force| over [touch, touch + 30 ms]: the first hit, set by the touch speed and the mass "
       "behind the tip. None without a touch."),
    _m("press_peak_n", "N", "contact", "lower",
       "Largest |contact force| over (touch + 30 ms, touch + 0.5 s]: the press after the hit, set by the stiffness "
       "and the torque cap. None without a touch or a sample in that window."),
    _m("touch_speed_mm_s", "mm/s", "contact", "none",
       "The true tool's 3-D speed over the step into the touch (context, not a score). None without a touch."),
    _m("overtravel_mm", "mm", "contact", "lower",
       "How far the reference ran past the point of touch into the obstacle (along the hardest contact's "
       "normal), floored at 0. None without a touch or a reference."),
    _m("gear_load_ratio_max", "", "gear", "lower",
       "Largest |gear torque| / the drive's rated gear torque, worst drive. None without gear torque."),
    _m("gear_momentary_ratio_max", "", "gear", "lower",
       "Largest |gear torque| / the drive's momentary (emergency) gear limit, worst drive. None without gear "
       "torque."),
    _m("cap_hold_max_s", "s", "health", "lower",
       "Longest unbroken stretch with one drive at its torque cap. 0 when none reached its cap."),
    _m("force_release_s", "s", "contact", "lower",
       "From the contact watch's stop until |contact force| stays under 5 N. None without a stop, or when it "
       "never stays under 5 N."),
    # the touch ladder, round 2 (amendment 9, §9.11.2): can a softened controller still reach the grasp height and the
    # belt
    _m("reach_error_mm", "mm", "contact", "lower",
       "1000 x (mean tool site z over the last 100 ms of the trajectory - the planned final z): how far above its "
       "plan the tool rests in free space (signed, + = above). None without a sample in that window."),
    _m("belt_gap_mm", "mm", "contact", "lower",
       "1000 x (lowest claw tip z from the band top to the trajectory's end - the belt's top): <= 0 means the tip "
       "reached the belt; a row that never touched has a positive gap. None without a sample there."),
)

BY_NAME: dict[str, MetricInfo] = {m.name: m for m in METRICS}

# Per-drive metrics (amendment 9, §9.5): keys `<name>.<joint>` in `metrics.touch.touch_metrics`' dict, one per drive
PER_JOINT_METRICS: tuple[MetricInfo, ...] = (
    _m("gear_peak_nm", "N·m", "gear", "lower", "Largest |gear torque| on this drive over the run."),
    _m("gear_load_ratio", "", "gear", "lower", "gear_peak_nm / this drive's rated gear torque."),
    # round 2 (§9.11.2): which drive sat at its cap, and for how long (cap_hold_max_s is their max)
    _m("cap_hold_s", "s", "health", "lower", "Longest unbroken stretch with this drive at its torque cap. 0 when it "
       "never reached it."),
)
if len(BY_NAME) != len(METRICS):
    raise RuntimeError("duplicate metric names")

FAMILIES: tuple[Family, ...] = (
    "tracking", "contact", "disturbance", "replanning", "timing", "health", "decomposition", "cost",
    "sequence", "collision", "gear",
)


def info(name: str) -> MetricInfo:
    try:
        return BY_NAME[name]
    except KeyError:
        raise KeyError(f"unknown metric {name!r}") from None
