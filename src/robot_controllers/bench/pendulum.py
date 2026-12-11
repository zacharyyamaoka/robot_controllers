"""The 1-DOF pendulum (the One Dof Test Rack's CAN 11 "Pendulum Arm") as a twin: one MuJoCo hinge behind the
moteus board model, arm_motion_bench's identified feed-forward and its fixed targets (CONTRACT amendment 5,
§5.8).

    from robot_controllers.bench.pendulum import pendulum_feedforward, pendulum_targets
    ff = pendulum_feedforward("rigid_body_coulomb")   # (1,) -> (1,), (N, 1) -> (N, 1): FF_MODEL

Zach, 2026-11-20: "and then also the 1 dof pendulum sim and real".

- **Frame.** q is the BOARD frame (rad), what moteus reports for CAN 11 through its 10:1, as
  arm_motion_bench's pendulum station, its twin and its tapes use it. Home is the gravity bottom, board +0.263
  (robots/pendulum.py:47).
- **Model.** `models/pendulum_can11_bare.xml`: bam_rack_twin's `bare_hinge_xml` with an identified gravity
  (one body on one hinge; half the axis inertia in a point mass that gives G·sin(q − bottom), half in the
  armature), filled with the twin of record can11-r18a's terms (arm_motion_bench
  baselines/pendulum_sim.py:84-89): G 4.42266 N·m, bottom 0.257822 rad, axis inertia 0.12011 kg·m², Coulomb
  1.12 N·m (frictionloss, it sticks), viscous 0.0873596 N·m·s/rad. The plant applies 1.04 × the board's torque
  (the twin's torque scale: the motor delivers more than moteus thinks). Not modelled: LuGre pre-sliding,
  Stribeck, the rotor ripple (provenance in `pendulum_can11_bare.json`).
- **Board.** CAN 11's flashed position loop, kp 400 N·m/rev and kd 8 N·m·s/rev (pendulum_sim.py:245-246, the
  deployment record), in the bench's N·m/rad (÷ 2π); cap 12.6 N·m (robots/pendulum.py:92); encoder 2^14 counts
  at the rotor through the 10:1 = 163840 per output rev. WHY not the ×2 the rig's runner sends on every
  command (kp_scale_cmd 2, pendulum_sim.py PD_FIELDS): `board_gains` means the board's configured gains; a
  layout that scales them says so (`gain_scale`, §5.3). The integrator (ki 16000, ilimit 0.5) is not modelled.
- **Feed-forward** (`pendulum_feedforward(name, model_error)`, pure, closed form), PHYSICAL output N·m in
  robot_models' parameter names (`models.JointFeedforward`): arm_motion_bench's frozen `pendulum_ff.FF_MODEL`
  (pendulum_ff.py:548), identified on the real rig in CAN 11's board torque (`IDENTIFIED_IN_BOARD_TORQUE`: G
  4.113478, bottom 0.252969, J 0.10572, Coulomb 0.612227·tanh(qd / 0.05), viscous 0.081449), × the kt it was
  identified under (`IDENTIFIED_KT_SCALE` 1.04): `rigid_body_coulomb` = 4.27802·sin(q − 0.252969) + 0.109949·qdd +
  0.636716·tanh(qd / 0.05) + 0.084707·qd; `rigid_body` without the Coulomb term; `gravity` the G term alone. So
  "the model exactly" (ModelError()) is the rig's real model, 3-8 % off the twin's truth (G 4.42, J 0.120), as the
  real arm's is. The plant's `write` is the driver edge: it divides the feed-forward by its kt belief
  (`to_board_torque`) so the board is told what it was told before; gains and caps stay board-native.
- **ModelError**: the one link's G and J × its link factor (the identified J is the axis total; the rotor's ~2
  % rides along: nothing on the rig separates it), Coulomb and viscous × the friction factor.
"""

from __future__ import annotations

import functools
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from robot_controllers.bench.arms import ArmSpec, register
from robot_controllers.bench.board import BoardConfig
from robot_controllers.bench.plant import PREROLL_S, TIME_TOLERANCE_S, ServoPlant
from robot_controllers.bench.types import HostTiming, Scene
from robot_controllers.models import JointFeedforward, ModelError, to_board_torque

ARM_NAME = "pendulum"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "pendulum_can11_bare.xml"
PENDULUM_JOINTS: tuple[str, ...] = ("can11",)
BOTTOM_RAD = (
    0.263  # board frame: arm_motion_bench robots/pendulum.py:47 (the probe fits +0.261 .. +0.263), the home
)
TIP_LENGTH_M = 0.339  # robots/pendulum.py:44 (CAD max radius): the tool
PENDULUM_HOME_Q: tuple[float, ...] = (BOTTOM_RAD,)
MOTEUS_RAD_PER_REV = 2.0 * math.pi
FEEDFORWARD_NAMES: tuple[str, ...] = ("gravity", "rigid_body", "rigid_body_coulomb")


@dataclass(frozen=True)
class PendulumTruth:
    """The twin's hidden truth (can11-r18a via pendulum_sim.py:84-89; the MJCF carries the mechanical terms)
    and the board as flashed."""

    gravity_nm: float = 4.42266
    gravity_bottom_rad: float = 0.257822
    inertia_kg_m2: float = 0.12011
    coulomb_nm: float = 1.12
    viscous_nm_s_rad: float = 0.0873596
    torque_scale: float = 1.04  # plant N·m per board N·m (pendulum_sim.py:86)
    torque_cap_nm: float = 12.6
    kp_moteus: float = 400.0  # N·m per output rev (pendulum_sim.py:245)
    kd_moteus: float = 8.0  # N·m·s per output rev (pendulum_sim.py:246)
    encoder_counts_per_rev: int = 2**14 * 10  # a 14-bit rotor encoder through the 10:1
    physics_dt_s: float = 0.00025  # 4 kHz, the boards' rate (the twin steps at 5 kHz)


PENDULUM_TRUTH = PendulumTruth()


IDENTIFIED_KT_SCALE = 1.04
"""Physical output N·m per CAN 11 board N·m when FF_MODEL was identified (the 2026-11-19 real sessions). The board
reports and commands torque as kt × i_q with moteus' kt belief from its measured Kv (8.27 / 113.0 = 0.0732 N·m/A at
the rotor, × 10 at the output; arm_motion_bench robots/pendulum.py:129); the twin of record can11-r18a found the hinge
feels 1.04 × that (pendulum_sim.py:86 TWIN_TORQUE_SCALE), so the true kt is ≈ 0.761 N·m/A at the output. Used twice:
once to convert the board-torque identification into physical N·m (FF_MODEL), and as the plant's default driver-edge
belief (`PendulumPlant(kt_scale=...)`), so the board is told exactly what it was told before the conversion."""


@dataclass(frozen=True)
class BoardTorqueIdentification:
    """The identified feed-forward AS IDENTIFIED, in CAN 11's BOARD torque: arm_motion_bench
    baselines/pendulum_ff.py:548 FF_MODEL, frozen there from the 2026-11-19 real sessions (`identify`), copied value
    for value. Provenance only: every model here runs on `physical(IDENTIFIED_KT_SCALE)`."""

    gravity_nm: float = 4.113478
    gravity_bottom_rad: float = 0.252969
    inertia_kg_m2: float = 0.10572
    coulomb_nm: float = 0.612227
    band_rad_s: float = 0.05
    viscous_nm_per_rad_s: float = 0.081449

    def physical(self, kt_scale: float) -> JointFeedforward:
        """These terms in physical output N·m (each torque term × `kt_scale`), in robot_models' parameter names."""
        return JointFeedforward(
            inertia_kg_m2=self.inertia_kg_m2 * kt_scale,
            gravity_nm=self.gravity_nm * kt_scale,
            gravity_bottom_rad=self.gravity_bottom_rad,
            coulomb_friction=self.coulomb_nm * kt_scale,
            viscous_friction=self.viscous_nm_per_rad_s * kt_scale,
            coulomb_band_rad_s=self.band_rad_s,
        )


IDENTIFIED_IN_BOARD_TORQUE = BoardTorqueIdentification()
FF_MODEL: JointFeedforward = IDENTIFIED_IN_BOARD_TORQUE.physical(IDENTIFIED_KT_SCALE)
"""The identified pendulum, physical output N·m: G 4.278 N·m, bottom 0.2530 rad, J 0.1099 kg·m², Coulomb 0.6367 N·m
(tanh band 0.05 rad/s), viscous 0.08471 N·m·s/rad."""


def scaled_model(model: JointFeedforward, model_error: ModelError | None) -> JointFeedforward:
    """`model` `model_error` away: G, J × the link factor; Coulomb, viscous × the friction factor."""
    if model_error is None or model_error.is_nominal:
        return model
    link = float(model_error.link_factors(1)[0])
    friction = float(model_error.friction_factor)
    return replace(
        model,
        gravity_nm=model.gravity_nm * link,
        inertia_kg_m2=model.inertia_kg_m2 * link,
        coulomb_friction=model.coulomb_friction * friction,
        viscous_friction=model.viscous_friction * friction,
    )


def _nominal(model_error: ModelError | None) -> ModelError | None:
    return None if model_error is None or model_error.is_nominal else model_error


class PendulumFeedforward:
    """`ff(q, qd, qdd) -> tau` (physical output N·m): (1,) -> (1,), (N, 1) -> (N, 1). Pure, closed form."""

    __slots__ = ("name", "model_error", "_model")

    def __init__(self, name: str, model_error: ModelError | None = None) -> None:
        if name not in FEEDFORWARD_NAMES:
            raise ValueError(f"unknown pendulum feed-forward {name!r}; known: {FEEDFORWARD_NAMES}")
        self.name = name
        self.model_error = _nominal(model_error)
        model = scaled_model(FF_MODEL, self.model_error)
        if name == "gravity":
            model = replace(model, inertia_kg_m2=0.0, coulomb_friction=0.0, viscous_friction=0.0)
        elif name == "rigid_body":
            model = replace(model, coulomb_friction=0.0)
        self._model = model

    def __call__(self, q: Any, qd: Any, qdd: Any) -> np.ndarray:
        return self._model(q, qd, qdd)

    def __getstate__(self) -> dict[str, Any]:
        return {"name": self.name, "model_error": self.model_error}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["name"], state["model_error"])

    def __repr__(self) -> str:
        error = "" if self.model_error is None else f", {self.model_error!r}"
        return f"pendulum_feedforward({self.name!r}{error})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PendulumFeedforward) and (other.name, other.model_error) == (
            self.name,
            self.model_error,
        )

    def __hash__(self) -> int:
        return hash(("pendulum_feedforward", self.name, self.model_error))


class PendulumMassMatrix:
    """`mass(q) -> [[J]]`: the identified axis inertia (1,) -> (1, 1), (N, 1) -> (N, 1, 1). Pure."""

    __slots__ = ("model_error", "_inertia")

    def __init__(self, model_error: ModelError | None = None) -> None:
        self.model_error = _nominal(model_error)
        self._inertia = scaled_model(FF_MODEL, self.model_error).inertia_kg_m2

    def __call__(self, q: Any) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        if q.ndim == 1:
            return np.full((1, 1), self._inertia)
        return np.full((q.shape[0], 1, 1), self._inertia)

    def __getstate__(self) -> dict[str, Any]:
        return {"model_error": self.model_error}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["model_error"])

    def __repr__(self) -> str:
        return (
            "pendulum_mass_matrix()"
            if self.model_error is None
            else f"pendulum_mass_matrix({self.model_error!r})"
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PendulumMassMatrix) and other.model_error == self.model_error

    def __hash__(self) -> int:
        return hash(("pendulum_mass_matrix", self.model_error))


def pendulum_feedforward(terms: str, model_error: ModelError | None = None) -> PendulumFeedforward:
    """The pendulum feed-forward named `terms` (`gravity`, `rigid_body`, `rigid_body_coulomb`): FF_MODEL
    `model_error` away; None and `ModelError()` are FF_MODEL exactly."""
    return PendulumFeedforward(terms, model_error)


def pendulum_mass_matrix(model_error: ModelError | None = None) -> PendulumMassMatrix:
    return PendulumMassMatrix(model_error)


def tool_position(q: Any) -> np.ndarray:
    """The tip, 0.339 m out, in the pivot frame (z up, x where the tip goes as q rises from the bottom): (L
    sin θ, 0, −L cos θ), θ = q − 0.263 (robots/pendulum.py's station kinematics). (1,) -> (3,), (N, 1) -> (N,
    3)."""
    q = np.asarray(q, dtype=np.float64)
    theta = np.atleast_2d(q)[:, 0] - BOTTOM_RAD
    out = np.stack(
        [TIP_LENGTH_M * np.sin(theta), np.zeros_like(theta), -TIP_LENGTH_M * np.cos(theta)], axis=1
    )
    return out[0] if q.ndim == 1 else out


# ── the model and the board ────────────────────────────────────────────────────────────────────────────────


def load_model() -> Any:
    import mujoco

    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@functools.lru_cache(maxsize=1)
def _plant_model() -> Any:
    return load_model()


@functools.lru_cache(maxsize=1)
def pendulum_board_config() -> BoardConfig:
    """CAN 11's board: kp 400 N·m/rev and kd 8 N·m·s/rev as N·m/rad, the 12.6 N·m cap, 163840 counts per
    output rev, the bench's encoder delay and velocity filter, 4 kHz."""
    truth = PENDULUM_TRUTH
    return BoardConfig(
        kp_nm_rad=(truth.kp_moteus / MOTEUS_RAD_PER_REV,),
        kd_nm_s_rad=(truth.kd_moteus / MOTEUS_RAD_PER_REV,),
        torque_cap_nm=(truth.torque_cap_nm,),
        rate_hz=1.0 / truth.physics_dt_s,
        encoder_counts_per_rev=truth.encoder_counts_per_rev,
    )


# ── bring-up: the datasheet torque cap and the hold gains (CONTRACT amendment 15, §15.2; additions only) ──────

# WHY typed here and not read from robotparts: the core depends on numpy and robot_msgs only. Sources: robotparts
# parts/jmc-60asm200-5-1024c (JMC selection list: rated 0.64 N·m, peak 1.3 N·m; torque coefficient 0.09 N·m/A),
# parts/stepperonline-ad60-g10-d14 (ratio 10, efficiency 97 %, peak torque 18 N·m), parts/mjbots-moteus-r4-11
# (peak phase current 100 A).
MOTOR_RATED_TORQUE_NM = 0.64
MOTOR_PEAK_TORQUE_NM = 1.3
MOTOR_TORQUE_COEFFICIENT_NM_A = 0.09
GEAR_RATIO = 10.0
GEAR_EFFICIENCY = 0.97
GEARBOX_PEAK_TORQUE_NM = 18.0
BOARD_PEAK_CURRENT_A = 100.0
# the hold's PD (N·m/rad, N·m·s/rad), sent with every command; `pendulum_hold_feedback` says why these numbers
HOLD_STIFFNESS_NM_RAD = 700.0
HOLD_DAMPING_NM_S_RAD = 17.2


# ── point-to-point moves (results/a_to_b_pendulum, bench/a_to_b.py; additions only) ─────────────────────────────

# robotparts parts/jmc-60asm200-5-1024c part.py: JMC's page "Max.speed (RPM) 3200"
MOTOR_MAX_SPEED_RPM = 3200.0
# The torque cap the real CAN 11 joint runs under (its hardware folder's cap_nm of record).
# WHY 12.416 and not a chosen number (Zach, 2026-11-13: a torque cap is the motor datasheet's PEAK × gear ratio ×
# gearbox efficiency, bounded by the gearbox rating and the board's current × Kt, never a hand-set conservative
# value): it is robot_models compose_servo(jmc-60asm200-5-1024c, stepperonline-ad60-g10-d14,
# mjbots-moteus-r4-11).peak_torque = 1.28 × 10 × 0.97 on robotparts 2c836c0, the smallest of the three bounds (gearbox
# max permissible 18 N·m; the board's servo.max_current_A × Kt ceiling read back 14.64 N·m on 2026-12-10). Cited, not
# derived: this package depends on neither robotparts nor robot_models; bam_ws
# src/core/bam_robot_descriptions tests/test_pendulum_from_parts.py recomputes the folder's value from the parts.
# It was 4.0 until 2026-12-10 (Milestone 2): that was a HOST-side cap from CAN 11's old station schedule, never a
# board config key, and below the ~4.66 N·m the rig needs to hold the link horizontal. The v0.2 a-to-b rung was
# planned and judged under 4.0 and keeps that number as its own (`a_to_b.A_TO_B_TORQUE_CAP_NM`).
# NOTE it is not `pendulum_torque_cap_nm()` (12.61): that one multiplies JMC's selection-list peak of 1.3 N·m, this
# one robotparts' datasheet 1.28 N·m. The folder of record uses the robotparts value, so the real joint does too.
BOARD_CONFIGURED_TORQUE_CAP_NM = 12.416


def pendulum_max_speed_rad_s() -> float:
    """The joint's speed limit from the datasheets (rad/s at the output): motor max 3200 r/min through the 10:1 =
    33.5 rad/s (robot_joint_limits `rules.motor_speed`)."""
    return MOTOR_MAX_SPEED_RPM * 2.0 * math.pi / 60.0 / GEAR_RATIO


def pendulum_board_config_at_configured_cap() -> BoardConfig:
    """CAN 11's board as it is configured today: `pendulum_board_config()` with the hardware folder's torque cap
    (`BOARD_CONFIGURED_TORQUE_CAP_NM`, 12.416 N·m since 2026-12-10)."""
    from dataclasses import replace

    return replace(pendulum_board_config(), torque_cap_nm=(BOARD_CONFIGURED_TORQUE_CAP_NM,))


def pendulum_torque_cap_nm() -> float:
    """The joint's torque cap from the datasheets (N·m at the output): motor peak × ratio × efficiency, unless
    the gearbox's peak rating or the board's peak current × the torque coefficient × ratio is lower. Here the
    motor binds: 1.3 × 10 × 0.97 = 12.61, under 18 and 90.

    WHY (Zach, 2026-11-13: "use the torque limit of the motor data sheet... plus the gear box"): a hand-set cap
    below the load makes the robot fail in ways that look like hardware problems. `PENDULUM_TRUTH.torque_cap_nm`
    (12.6) is this number."""
    motor = MOTOR_PEAK_TORQUE_NM * GEAR_RATIO * GEAR_EFFICIENCY
    board = BOARD_PEAK_CURRENT_A * MOTOR_TORQUE_COEFFICIENT_NM_A * GEAR_RATIO
    return min(motor, GEARBOX_PEAK_TORQUE_NM, board)


def pendulum_rated_torque_nm() -> float:
    """The torque the joint may hold continuously (N·m at the output): motor rated × ratio × efficiency = 6.21."""
    return MOTOR_RATED_TORQUE_NM * GEAR_RATIO * GEAR_EFFICIENCY


def pendulum_hold_feedback() -> Any:
    """The PD a bring-up hold sends with every command: `PD(700, 17.2)` (N·m/rad, N·m·s/rad).

    WHY 700 (Zach, 2026-11-13: no integrator; fix a steady error "with homing, FF or stiffness"): with dry
    friction and no integrator the joint stops wherever the spring's torque falls inside the friction band, so
    the steady error is about friction / stiffness. 2 × the identified Coulomb torque (0.612 N·m) over the 0.1°
    gate is 701 N·m/rad. The CAN 11 board's as-found gain is 127.3 N·m/rad (kp 800 per rev, config-write receipts; the older 63.7 / 400 per rev was stale after the 11-30 re-flash), which leaves about 0.25°. The real joint limit-cycles above about 254.6 N·m/rad (509 oscillates at 10 °/s, 700 limit-cycles); 254.6 is the kept quiet rung, and with gravity and friction feed-forward it holds within 0.06° worst. The damping is critical on the
    identified axis inertia, 2·√(700 × 0.1057) = 17.2.
    WHY sent per command and not flashed (Zach, 2026-11-30: boards never limit performance): the board keeps its
    configured gains for everything else; moteus takes kp and kd with each command.
    Never run on hardware: 11 × the flashed stiffness is a twin result until the rig's owner tries it."""
    from robot_controllers.models import PD

    return PD(HOLD_STIFFNESS_NM_RAD, HOLD_DAMPING_NM_S_RAD)


class PendulumPlant(ServoPlant):
    """The `pendulum` plant: the bare hinge in MuJoCo behind CAN 11's board model (the interface of
    `PlanarArmPlant`; no belt, no pushes, no payload). The hinge feels the board's torque × 1.04 (the truth).

    Commands arrive in physical output N·m (every feed-forward speaks it) and `write` is the driver edge: it
    converts them to the board's torque with the driver's kt belief `kt_scale` (physical N·m per board N·m,
    `to_board_torque`); the board, its configured gains and cap, and the recorded `tau` / `tau_ff` stay in board
    torque, as moteus' own registers do. The default belief is IDENTIFIED_KT_SCALE (the calibrated driver); a
    driver that believes the board (`kt_scale=1.0`) under-delivers by the truth's 1.04."""

    name = ARM_NAME
    joint_names: tuple[str, ...] = PENDULUM_JOINTS

    def __init__(
        self,
        *,
        board_config: BoardConfig | None = None,
        truth: PendulumTruth = PENDULUM_TRUTH,
        kt_scale: float = IDENTIFIED_KT_SCALE,
    ) -> None:
        self.truth = truth
        self.kt_scale = float(kt_scale)
        super().__init__(board_config or pendulum_board_config(), truth.physics_dt_s)
        self._gravity = PendulumFeedforward("gravity")

    def write(self, command: Any, defines: Any = None) -> Any:
        """The driver edge: `command` (physical output N·m) to board torque with `kt_scale`, then onto the bus."""
        return super().write(to_board_torque(command, self.kt_scale), defines)

    def _board_hold(self, start_q: np.ndarray) -> np.ndarray:
        """The pre-roll's hold feed-forward, in board torque: the identified gravity through the driver edge."""
        return self._gravity(start_q, np.zeros(1), np.zeros(1)) / self.kt_scale

    @property
    def home_q(self) -> tuple[float, ...]:
        return PENDULUM_HOME_Q

    def tool_position(self, q: Any) -> np.ndarray:
        return tool_position(q)

    def reset(
        self,
        scene: Scene,
        seed: int = 0,
        *,
        timing: HostTiming | None = None,
        duration_s: float = 5.0,
    ) -> None:
        """A new episode, as `PlanarArmPlant.reset`: the hinge at rest at `scene.start_q` (or the bottom), the
        board holding it with the identified gravity feed-forward through a 20 ms unrecorded pre-roll."""
        import mujoco

        if scene.belt or scene.pushes:
            raise ValueError("the pendulum plant has no belt and takes no pushes")
        if scene.payload_kg:
            raise ValueError("the pendulum plant carries no payload (its arm is the rig's own)")
        self._mujoco = mujoco
        self.scene = scene
        self.seed = int(seed)
        self.timing = timing or HostTiming()
        self._reset_bus(seed, self.timing)
        self.contact_calibration = None
        start_q = np.asarray(scene.start_q if scene.start_q is not None else self.home_q, dtype=float)
        if start_q.shape != (1,):
            raise ValueError(f"start_q must be 1 joint angle, got {start_q}")
        model = _plant_model()
        # the scene's hard stop (Scene.stops) as a joint-range limit on a private copy
        # (ServoPlant._stopped_model)
        self._model = model = self._stopped_model(model, scene, [model.joint("can11").id], start_q)
        self._data = data = mujoco.MjData(model)
        self.start_q = tuple(float(v) for v in start_q)
        data.qpos[0] = start_q[0]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        self._warnings_seen = self._warning_count()
        self.events: list[dict[str, Any]] = []
        preroll_ticks = int(round(PREROLL_S / self._dt))
        self._first_k = -preroll_ticks
        self._k = self._first_k
        self.boards.reset(self._first_k * self._dt, start_q, feedforward=self._board_hold(start_q))
        self._allocate(preroll_ticks + int(math.ceil(duration_s / self._dt)) + 8)
        self._last_sample_k: int | None = None
        self._seq = 0
        self._writes = 0
        self._now = self._first_k * self._dt
        self.advance(0.0)

    def advance(self, until: float) -> None:
        """Run physics and the board over every tick with k * dt < `until` (s)."""
        mujoco, model, data, boards = self._mujoco, self._model, self._data, self.boards
        dt, scale = self._dt, float(self.truth.torque_scale)
        qpos, qvel, qfrc = data.qpos, data.qvel, data.qfrc_applied
        stops = bool(self._stops)
        first_k = self._first_k
        k = self._k
        while k * dt < until - TIME_TOLERANCE_S:
            t = k * dt
            if k - first_k >= self._capacity:
                self._grow()
            q_true = float(qpos[0])
            qd_true = float(qvel[0])
            tau = boards.step(t, (q_true,))
            qfrc[0] = scale * tau[0]
            mujoco.mj_step(model, data)
            if stops:
                self._record_stops(k, t)
            row = k - first_k
            self._sample_q[row] = boards.measured_position
            self._sample_qd[row] = boards.measured_velocity
            self._sample_tau[row] = tau
            for joint in boards.watchdog_entries:
                self.events.append({"t": t, "kind": "watchdog", "joint": self.joint_names[joint]})
            if k >= 0:
                self._t[k] = t
                self._q[k] = q_true
                self._qd[k] = qd_true
                self._tau[k] = tau
                self._at_cap[k] = boards.at_cap
                self._mode[k] = boards.mode
                theta = q_true - BOTTOM_RAD
                self._tool_pos[k] = (TIP_LENGTH_M * math.sin(theta), 0.0, -TIP_LENGTH_M * math.cos(theta))
                self._tau_ff[k] = boards.tau_ff
                self._tau_fb_board[k] = boards.tau_fb
                self._latched_tick[k] = boards.latched_tag
            k += 1
        self._k = k
        self._now = max(self._now, float(until))
        self._check_divergence()

    def meta(self) -> dict[str, Any]:
        return {
            "plant": self.name,
            "physics_dt_s": self._dt,
            "preroll_s": -self._first_k * self._dt,
            "start_q": list(self.start_q),
            "board": asdict(self.board_config),
            "truth": asdict(self.truth),
            "driver_kt_scale": self.kt_scale,
            "model": MODEL_PATH.name,
            "tool": f"the tip, {TIP_LENGTH_M} m out",
        }


# ── the targets ────────────────────────────────────────────────────────────────────────────────────────────

# WHY dev-007 at 0.5 as the base (nominal) path: the real showcase (arm_motion_bench
# scripts/pendulum_showcase.py SEGMENTS) played the v2 dev tour from the bottom and ran tasks 005-007 at 0.5,
# 007 being its 138 deg (63 cm) swing, so a real log of it compares one to one with path@nominal.
PATH_TAPE = "pendulum/workspace-dev-007__s0.5.npz"


@functools.lru_cache(maxsize=1)
def pendulum_targets() -> tuple[Any, ...]:
    """The pendulum's fixed targets (§5.4): dev-007 at 0.5 time-scaled to slow / nominal / fast, lane A's
    sweep around the bottom, the collision; path runs start at the tape's start. R2's gates, 100 Hz host."""
    from robot_controllers.bench.arm_tapes import TapeScript, tape_targets
    from robot_controllers.bench.rungs import rung

    base = rung("R2.FastFreeSpace")
    return tape_targets(
        ARM_NAME,
        TapeScript(PATH_TAPE, ARM_NAME),
        gates=base.gates,
        timing=HostTiming(),
        path_text="arm_motion_bench's pendulum workspace v2 dev-007 tape at 0.5 "
        "(a 138 deg swing, bam_ruckig)",
    )


# ── the registry ───────────────────────────────────────────────────────────────────────────────────────────


def _plant(board_config: BoardConfig | None = None) -> PendulumPlant:
    return PendulumPlant(board_config=board_config)


def _feedforward(name: str, model_error: ModelError | None = None) -> PendulumFeedforward:
    return PendulumFeedforward(name, model_error)


def _targets() -> tuple[Any, ...]:
    raise NotImplementedError(
        "the pendulum's Target records land with lane A's bench.targets (CONTRACT §5.4)"
    )


SPEC = register(
    ArmSpec(
        name=ARM_NAME,
        title="1-DOF pendulum (CAN 11)",
        joint_names=PENDULUM_JOINTS,
        home_q=PENDULUM_HOME_Q,
        plant=_plant,
        board_config=pendulum_board_config,
        feedforward=_feedforward,
        mass_matrix=pendulum_mass_matrix,
        tool_position=tool_position,
        targets=pendulum_targets,
        real_station="pendulum",
    )
)
