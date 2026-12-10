"""Every controller robot_controllers knows, grouped by black box. The site's sidebar and the bench read this.

Built controllers have a `target`; planned ones are the standard set from the controller-metrics prior-art note
(ros2_control, CRISP) that is not built yet, listed so the enumeration is honest about what is missing.
"""

from __future__ import annotations

from robot_msgs.control import JointCommandSequence, ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory, PoseTrajectory

from robot_controllers.core import Box, ControllerSpec

JOINT_TRAJECTORY = Box(JointTrajectory)
JOINT_COMMAND_SEQUENCE = Box(JointCommandSequence)
POSE_TRAJECTORY = Box(PoseTrajectory)
SERVO_COMMAND = Box(ServoCommand)
# WHY a box of its own (amendment 15; Zach, 2026-11-12: same input and output types = the same black box): "stay
# at this pose" is one input, a JointState, and the two bring-up controllers answer it two ways: stiffly, or so
# lightly that a hand can move the pose.
JOINT_STATE = Box(JointState)

BOXES: tuple[Box, ...] = (JOINT_TRAJECTORY, JOINT_COMMAND_SEQUENCE, POSE_TRAJECTORY, SERVO_COMMAND, JOINT_STATE)

_JT = "robot_controllers.controllers.joint_trajectory"
_JI = "robot_controllers.controllers.joint_impedance"
_LC = "robot_controllers.controllers.layout"

CONTROLLERS: tuple[ControllerSpec, ...] = (
    # ── JointTrajectory → ServoCommand ────────────────────────────────────────────────────────────────────
    ControllerSpec(
        name="joint_trajectory_controller",
        title="Joint trajectory controller",
        box=JOINT_TRAJECTORY,
        runs_on="board",
        summary="Samples the trajectory at the time since it started and streams position, velocity and "
        "feed-forward to the board's own PD; a late tick skips ahead, so it stays on schedule.",
        target=f"{_JT}:JointTrajectoryController",
        config_target=f"{_JT}:JointTrajectoryConfig",
        prior_art=("ros2_control joint_trajectory_controller",),
    ),
    ControllerSpec(
        name="joint_trajectory_controller_cpp",
        title="Joint trajectory controller (C++)",
        box=JOINT_TRAJECTORY,
        runs_on="board",
        summary="The joint trajectory controller's law compiled from a header-only C++17 implementation (no "
        "allocation in a tick), the same law the bam_ws moteus controller node runs in its real-time thread.",
        target=f"{_JT}_cpp:JointTrajectoryControllerCpp",
        config_target=f"{_JT}:JointTrajectoryConfig",
        prior_art=(
            "ros2_control joint_trajectory_controller (C++)",
            "robot_controllers joint_trajectory_controller",
        ),
        variant_of="joint_trajectory_controller",
        implementation="cpp",
    ),
    ControllerSpec(
        name="compliant_trajectory_controller",
        title="Compliant trajectory controller",
        box=JOINT_TRAJECTORY,
        runs_on="board",
        summary="The joint trajectory controller's law on the trajectory's plain path, plus the stiffness, damping "
        "and torque cap the trajectory plans per sample (a CompliantJointTrajectory) in every command, so a touch "
        "can be planned soft; a plain trajectory gets the joint trajectory controller's commands exactly.",
        target="robot_controllers.controllers.compliant_trajectory:CompliantTrajectoryController",
        config_target=f"{_JT}:JointTrajectoryConfig",
        prior_art=(
            "ros2_control joint_trajectory_controller",
            "moteus per-command kp_scale / kd_scale",
            "bam_ws fullarm_jtc (per-frame kp_scale / kd_scale)",
        ),
        # WHY this box (amendment 9.2; Zach, 2026-11-12: same input and output types = the same black box): the
        # compliant type reduces to a JointTrajectory (nominal()), so it is a richer message into the JTC's box
        variant_of="joint_trajectory_controller",
    ),
    ControllerSpec(
        name="tape_feeder",
        title="Tape feeder",
        box=JOINT_TRAJECTORY,
        runs_on="board",
        summary="Sends the trajectory's next sample every tick, whatever the clock says (bam_controllers v1); "
        "a late tick slips the rest of the trajectory and it refuses a new trajectory while running.",
        target=f"{_JT}:TapeFeeder",
        config_target=f"{_JT}:TapeFeederConfig",
        prior_art=("bam_controllers v1 (bam_ws, 2026-07-28)",),
        variant_of="joint_trajectory_controller",
    ),
    ControllerSpec(
        name="joint_impedance_board",
        title="Joint impedance on the board",
        box=JOINT_TRAJECTORY,
        runs_on="board",
        summary="Renders a joint spring and damper on the servo board: sends stiffness and damping with every "
        "setpoint, so the board's fast PD closes the impedance (moteus kp_scale / kd_scale).",
        target=f"{_JI}:JointImpedanceController",
        config_target=f"{_JI}:JointImpedanceConfig",
        default_config={"location": "board"},
        prior_art=("CRISP joint impedance", "bam_impedance_controller JOINT mode"),
    ),
    ControllerSpec(
        name="joint_impedance_host",
        title="Joint impedance on the host",
        box=JOINT_TRAJECTORY,
        runs_on="host",
        summary="Computes the same spring and damper on the host as a torque, with the board's gains at zero; "
        "the law closes at the host rate, behind the bus delay.",
        target=f"{_JI}:JointImpedanceController",
        config_target=f"{_JI}:JointImpedanceConfig",
        default_config={"location": "host"},
        prior_art=("CRISP torque-mode impedance", "bam_impedance_controller TORQUE mode"),
        variant_of="joint_impedance_board",
    ),
    ControllerSpec(
        name="joint_impedance_host_spring",
        title="Host spring, board damper",
        box=JOINT_TRAJECTORY,
        runs_on="split",
        summary="Puts the spring on the host as a torque and the damper on the board (kp 0, kd > 0), so damping "
        "acts at board rate while the host shapes stiffness.",
        target=f"{_JI}:JointImpedanceController",
        config_target=f"{_JI}:JointImpedanceConfig",
        default_config={"location": "host_spring"},
        prior_art=("bam_impedance_controller HOST_SPRING mode",),
        variant_of="joint_impedance_board",
    ),
    ControllerSpec(
        name="layout_controller",
        title="Layout controller",
        box=JOINT_TRAJECTORY,
        runs_on="board",
        summary="Feed-forward and feedback are pure functions placed by a Layout (plan time, host or board, "
        "and how often); its default forwards the trajectory and lets the board's own PD close the loop, the "
        "simple JTC, and every other built controller here is one of its layouts.",
        target=f"{_LC}:LayoutController",
        config_target=f"{_LC}:LayoutConfig",
        prior_art=("ros2_control chained controllers", "Drake InverseDynamicsController"),
    ),
    # Planned components of the feed-forward x feedback x layout space (amendment 3): each is one pure model
    # or one placement the layout sweep cannot reach yet.
    ControllerSpec(
        name="disturbance_observer_feedforward",
        title="Disturbance observer feed-forward",
        box=JOINT_TRAJECTORY,
        runs_on="host",
        maturity="planned",
        summary="Estimates the unmodelled joint torque on the host from the commanded torque and the "
        "measured motion through a nominal inverse model and feeds it forward, so feedback only closes what "
        "the observer misses.",
        prior_art=("Ohnishi disturbance observer (DOB)",),
    ),
    ControllerSpec(
        name="iterative_learning_feedforward",
        title="Iterative learning feed-forward",
        box=JOINT_TRAJECTORY,
        runs_on="board",
        maturity="planned",
        summary="Learns the trajectory's effort column at plan time from the feedback torque of earlier "
        "repeats of the same trajectory, so a repeated motion converges toward zero feedback while the "
        "board's PD closes the rest.",
        prior_art=("Iterative learning control (Arimoto, 1984)",),
    ),
    ControllerSpec(
        name="joint_pid_board_integrator",
        title="Joint PID, integrator on the board",
        box=JOINT_TRAJECTORY,
        runs_on="board",
        maturity="planned",
        summary="Adds the board's integral term (moteus ki with its windup limit) to the position-mode PD, "
        "scored with an integral_share_pct beside fb_share_pct.",
        prior_art=("moteus position mode ki / ilimit",),
    ),
    ControllerSpec(
        name="joint_pid_host_integrator",
        title="Joint PID, integrator on the host",
        box=JOINT_TRAJECTORY,
        runs_on="host",
        maturity="planned",
        summary="Integrates the position error on the host and sends it as feed-forward while the board "
        "keeps its PD, the settle integrators that hold a joint against friction.",
        prior_art=("BAM FB hold_friction settle integrators (arm_motion_bench)",),
    ),
    ControllerSpec(
        name="model_predictive_controller",
        title="Model predictive controller",
        box=JOINT_TRAJECTORY,
        runs_on="host",
        maturity="planned",
        summary="Re-solves a torque plan over a short horizon of the trajectory at a low host rate and "
        "streams its first part to the boards, trading host compute for anticipating limits and the model.",
        prior_art=("OCS2 MPC (ETH Zurich)", "acados"),
    ),
    ControllerSpec(
        name="torque_feedback_controller",
        title="Torque feedback controller",
        box=JOINT_TRAJECTORY,
        runs_on="split",
        maturity="planned",
        summary="Compensates gravity on the host and lets the board damp the joints, so a person can guide "
        "the arm by hand (hand guiding) while it holds its own weight.",
        prior_art=("CRISP TorqueFeedbackController", "bam_gravity_comp"),
    ),
    ControllerSpec(
        name="cartesian_impedance_controller",
        title="Cartesian impedance controller",
        box=JOINT_TRAJECTORY,
        runs_on="split",
        maturity="planned",
        summary="A Cartesian spring and damper mapped to the joints through the Jacobian (needs a kinematics "
        "model); the unmerged bam_impedance_controller lane has four ways to split it.",
        prior_art=("CRISP CartesianController", "bam_impedance_controller (unmerged lane)"),
    ),
    ControllerSpec(
        name="cartesian_admittance_controller",
        title="Cartesian admittance controller",
        box=JOINT_TRAJECTORY,
        runs_on="host",
        maturity="planned",
        summary="Bends the trajectory by a virtual mass-spring-damper driven by a measured wrench; needs a force "
        "signal the rack does not have yet.",
        prior_art=("ros2_controllers admittance_controller", "CRISP admittance"),
    ),
    # ── JointCommandSequence → ServoCommand ───────────────────────────────────────────────────────────────
    ControllerSpec(
        name="joint_command_sequence_controller",
        title="Joint command sequence controller",
        box=JOINT_COMMAND_SEQUENCE,
        runs_on="board",
        summary="Runs a JointCommandSequence step by step (hold, move by, move to, limp) until each step's "
        "done-when fires, with a speed guard that sends every joint limp.",
        target="robot_msgs.control.sequence_controller:JointCommandSequenceController",
        prior_art=("ros2 motion_primitives_controllers (nearest)", "bam_fivebar_recovery home button"),
    ),
    # ── PoseTrajectory → ServoCommand ─────────────────────────────────────────────────────────────────────
    # WHY a new name and not the planned `cartesian_admittance_controller` above: that one is a JointTrajectory-box
    # controller (bend a joint trajectory by a wrench); this one takes a pose path. WHY this box (amendments 6-7): the input is the tool's pose path; along the force axis the path only says where
    # the motion starts, and the set force replaces it. Surface following itself is a skill (robot_skills follow_surface).
    ControllerSpec(
        name="force_admittance_controller",
        title="Force admittance controller (Cartesian)",
        box=POSE_TRAJECTORY,
        runs_on="host",
        summary="Tracks a tool pose path except along one axis, where it holds a set force read from the wrist F/T "
        "(admittance: speed = force error / damping) on top of the arm's stiff position servo; a skill can drive it "
        "setpoint by setpoint.",
        target="robot_controllers.controllers.cartesian_admittance:CartesianAdmittanceController",
        config_target="robot_controllers.controllers.cartesian_admittance:CartesianAdmittanceConfig",
        prior_art=(
            "Raibert & Craig 1981 hybrid position/force control",
            "UR force_mode (admittance on a position-controlled arm)",
            "ros2_controllers admittance_controller",
        ),
    ),
    ControllerSpec(
        name="operational_space_controller",
        title="Operational space controller",
        box=POSE_TRAJECTORY,
        runs_on="host",
        maturity="planned",
        summary="Tracks a tool pose trajectory with task-space torques through the operational-space inertia.",
        prior_art=("CRISP OSC", "Khatib 1987"),
    ),
    # ── ServoCommand → ServoCommand ───────────────────────────────────────────────────────────────────────
    ControllerSpec(
        name="forward_command_controller",
        title="Forward command controller",
        box=SERVO_COMMAND,
        runs_on="board",
        maturity="planned",
        summary="Passes the latest servo command through, with limits; the baseline for teleop and tests.",
        prior_art=("ros2_controllers forward_command_controller",),
    ),
    # ── JointState → ServoCommand (amendment 15: bring-up) ────────────────────────────────────────────────
    ControllerSpec(
        name="joint_hold_controller",
        title="Joint hold controller",
        box=JOINT_STATE,
        runs_on="board",
        summary="Holds a pose: the board's PD on the pose plus the gravity torque of a feed-forward model at "
        "that pose. PD and feed-forward only, no integrator, no state: every tick sends the same command.",
        target="robot_controllers.controllers.joint_hold:JointHoldController",
        config_target="robot_controllers.controllers.joint_hold:JointHoldConfig",
        prior_art=("ros2_control joint_trajectory_controller (holding its end)", "robot_msgs hold()"),
    ),
    ControllerSpec(
        name="gravity_compensation_controller",
        title="Gravity compensation controller",
        box=JOINT_STATE,
        runs_on="board",
        summary="Holds the pose it is left at while a feed-forward model carries the weight: a weak board spring "
        "to a setpoint that a moving joint drags along, so a hand can guide the arm and it stays where it is "
        "let go. PD and feed-forward only; it also reports the spring torque as what the model is missing.",
        target="robot_controllers.controllers.gravity_compensation:GravityCompensationController",
        config_target="robot_controllers.controllers.gravity_compensation:GravityCompensationConfig",
        prior_art=(
            "gravity_compensation_controller_agent S006 / S007 (drag setpoint with hysteresis)",
            "reBot demo 10 (speed-gated re-latch)",
            "bam_gravity_comp",
        ),
    ),
)

_BY_NAME = {spec.name: spec for spec in CONTROLLERS}
if len(_BY_NAME) != len(CONTROLLERS):
    raise RuntimeError("duplicate controller names in the registry")


def controller(name: str) -> ControllerSpec:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(f"no controller named {name!r}; known: {sorted(_BY_NAME)}") from None


def in_box(box: Box, *, built_only: bool = False) -> tuple[ControllerSpec, ...]:
    return tuple(s for s in CONTROLLERS if s.box == box and (s.maturity == "built" or not built_only))


def box_by_slug(slug: str) -> Box:
    for box in BOXES:
        if box.slug == slug:
            return box
    raise KeyError(f"no box {slug!r}; known: {[b.slug for b in BOXES]}")
