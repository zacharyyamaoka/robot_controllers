"""Feed-forward and feedback as pure functions, and the layout that says where and how often each is evaluated
(CONTRACT amendment 3, §3.1-3.2).

Zach, 2026-11-20: "The feedforward models it should accept as pure functions. the feedback model as well.
Success to me looks like: Given a feed forward model, Given a feedback model. what is the best way you
basically lay these things out...?"

    from robot_controllers.models import PD, InertiaScaledPD, Layout, ZERO_FEEDFORWARD
    ff = lambda q, qd, qdd: 3.0 * np.cos(q)            # a FeedforwardModel: (q, qd, qdd) -> tau
    fb = PD((300.0, 200.0), (7.5, 4.0))                 # a FeedbackModel the board can close: it has gains()
    layout = Layout("plan", "board")                    # ff once per trajectory sample, fb on the servo board

Conventions for both kinds of model: numpy float arrays in the trajectory's joint order, SI (rad, rad/s,
rad/s², N·m); shape `(n,)` -> `(n,)` and `(N, n)` -> `(N, n)`. **Pure:** no state, no clock, no I/O, no
randomness; equal inputs give equal outputs and the inputs are never written. A feedback that a servo board
can close also has `gains(q_ref) -> (kp, kd)` and is exactly `kp·(q_ref − q) + kd·(qd_ref − qd)` with those
gains; one without `gains` runs on the host only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

FeedforwardModel = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""`ff(q, qd, qdd) -> tau`: the torque that makes the arm follow (q, qd, qdd), from a model of it, in PHYSICAL
output-shaft N·m. Never a board's torque: what a board is told (its torque or current through its kt belief) is
converted at the driver edge (`to_board_torque`), so a feed-forward shares its parameters with robot_models'
datasheet models one for one (`JointFeedforward`, `servo_feedforward`)."""


@runtime_checkable
class FeedbackModel(Protocol):
    """`fb(q_ref, qd_ref, q, qd) -> tau`: the torque that pulls the measured state toward the reference."""

    def __call__(
        self, q_ref: np.ndarray, qd_ref: np.ndarray, q: np.ndarray, qd: np.ndarray
    ) -> np.ndarray: ...


@runtime_checkable
class BoardFeedback(FeedbackModel, Protocol):
    """A feedback a servo board can close: exactly `kp·(q_ref − q) + kd·(qd_ref − qd)` with `gains(q_ref)`."""

    def gains(self, q_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


def has_gains(feedback: Any) -> bool:
    """Whether `feedback` can move onto the board (it says which kp, kd it is)."""
    return feedback is not None and callable(getattr(feedback, "gains", None))


def _per_joint(value: Any, name: str) -> float | tuple[float, ...]:
    """A gain as a float or a tuple of floats, finite and >= 0 (the board only takes non-negative gains)."""
    if np.ndim(value) == 0:
        number = float(value)
        if not (math.isfinite(number) and number >= 0.0):
            raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
        return number
    numbers = tuple(float(v) for v in value)
    if not numbers or not all(math.isfinite(v) and v >= 0.0 for v in numbers):
        raise ValueError(f"{name} values must be finite and >= 0, got {value!r}")
    return numbers


@dataclass(frozen=True)
class PD:
    """Constant-gain joint PD, `tau = kp·(q_ref − q) + kd·(qd_ref − qd)`; one value, or one per joint."""

    kp_nm_rad: float | tuple[float, ...]
    kd_nm_s_rad: float | tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kp_nm_rad", _per_joint(self.kp_nm_rad, "kp_nm_rad"))
        object.__setattr__(self, "kd_nm_s_rad", _per_joint(self.kd_nm_s_rad, "kd_nm_s_rad"))
        kp = np.asarray(self.kp_nm_rad, dtype=np.float64)
        kd = np.asarray(self.kd_nm_s_rad, dtype=np.float64)
        kp.setflags(write=False)
        kd.setflags(write=False)
        # WHY cached arrays outside the fields: the law runs every tick, and a tuple -> array conversion per
        # call would be most of its cost. Not fields, so equality, hashing and the ledger see only the gains.
        object.__setattr__(self, "_kp", kp)
        object.__setattr__(self, "_kd", kd)

    def __call__(self, q_ref: Any, qd_ref: Any, q: Any, qd: Any) -> np.ndarray:
        return self._kp * (np.asarray(q_ref, dtype=np.float64) - q) + self._kd * (
            np.asarray(qd_ref, dtype=np.float64) - qd
        )

    def gains(self, q_ref: Any) -> tuple[np.ndarray, np.ndarray]:
        shape = np.shape(q_ref)
        return np.broadcast_to(self._kp, shape).copy(), np.broadcast_to(self._kd, shape).copy()


@dataclass(frozen=True)
class InertiaScaledPD:
    """Computed-torque feedback: `tau = M(q)·(ωn²·e + 2ζωn·ė)`, e = q_ref − q, ωn = 2π·bandwidth.

    On the host it uses the full mass matrix at the measured q. `gains(q_ref)` is the diagonal part a board
    can render, `diag(M(q_ref))·ωn²` and `diag(M(q_ref))·2ζωn`; the coupling is dropped there, which is that
    layout's measured
    cost. `mass_matrix(q) -> (n, n)` must itself be pure.
    """

    bandwidth_hz: float
    damping_ratio: float
    mass_matrix: Callable[[np.ndarray], np.ndarray]

    def __post_init__(self) -> None:
        bandwidth, ratio = float(self.bandwidth_hz), float(self.damping_ratio)
        if not (math.isfinite(bandwidth) and bandwidth > 0.0):
            raise ValueError(f"bandwidth_hz must be finite and > 0, got {self.bandwidth_hz!r}")
        if not (math.isfinite(ratio) and ratio >= 0.0):
            raise ValueError(f"damping_ratio must be finite and >= 0, got {self.damping_ratio!r}")
        if not callable(self.mass_matrix):
            raise TypeError("mass_matrix must be a function q -> (n, n)")
        object.__setattr__(self, "bandwidth_hz", bandwidth)
        object.__setattr__(self, "damping_ratio", ratio)

    @property
    def natural_frequency_rad_s(self) -> float:
        return 2.0 * math.pi * self.bandwidth_hz

    def __call__(self, q_ref: Any, qd_ref: Any, q: Any, qd: Any) -> np.ndarray:
        wn = self.natural_frequency_rad_s
        q = np.asarray(q, dtype=np.float64)
        demand = wn**2 * (np.asarray(q_ref, dtype=np.float64) - q) + 2.0 * self.damping_ratio * wn * (
            np.asarray(qd_ref, dtype=np.float64) - qd
        )
        if q.ndim == 1:
            return np.asarray(self.mass_matrix(q), dtype=np.float64) @ demand
        return np.stack(
            [
                np.asarray(self.mass_matrix(row), dtype=np.float64) @ d
                for row, d in zip(q, demand, strict=True)
            ]
        )

    def gains(self, q_ref: Any) -> tuple[np.ndarray, np.ndarray]:
        wn = self.natural_frequency_rad_s
        q_ref = np.asarray(q_ref, dtype=np.float64)
        if q_ref.ndim == 1:
            diagonal = np.diag(np.asarray(self.mass_matrix(q_ref), dtype=np.float64)).copy()
        else:
            diagonal = np.stack(
                [np.diag(np.asarray(self.mass_matrix(row), dtype=np.float64)) for row in q_ref]
            )
        return diagonal * wn**2, diagonal * (2.0 * self.damping_ratio * wn)


class _ZeroFeedforward:
    """`tau = 0`, the shape of q. A named singleton (not a lambda) so its repr in a ledger is stable."""

    __slots__ = ()

    def __call__(self, q: Any, qd: Any, qdd: Any) -> np.ndarray:
        return np.zeros(np.shape(q), dtype=np.float64)

    def __repr__(self) -> str:
        return "ZERO_FEEDFORWARD"


ZERO_FEEDFORWARD = _ZeroFeedforward()


# ── one joint's feed-forward in robot_models' parameters, and the driver edge ────────────────────────────────────
# WHY (Zach, 2026-12-11, on the pendulum feed-forward identified in the moteus board's torque: "yes that needs to be
# updated"): a model identified in what a board believes it outputs can share no parameter with a datasheet model
# without a kt fudge factor. Feed-forwards speak physical N·m in robot_models' names; the kt belief lives at the edge.


@dataclass(frozen=True)
class JointFeedforward:
    """One joint's rigid-body feed-forward in robot_models' standard parameters, physical output-shaft N·m:

        tau = inertia_kg_m2·q̈ + gravity_nm·sin(q − gravity_bottom_rad)
              + coulomb_friction·s(q̇) + viscous_friction·q̇,    s = tanh(q̇ / coulomb_band_rad_s), sign() at band 0

    The names are robot_models' (`ServoJoint.inertia_kg_m2`, `gravity_nm`, `gravity_bottom_rad`; the servo family's
    `coulomb_friction`, `viscous_friction`), so a bound rung fills it (`from_servo_joint`). (n,) -> (n,), (N, n) ->
    (N, n), every joint with the same terms (one-joint arms). Pure."""

    inertia_kg_m2: float
    gravity_nm: float = 0.0
    gravity_bottom_rad: float = 0.0
    coulomb_friction: float = 0.0
    viscous_friction: float = 0.0
    coulomb_band_rad_s: float = 0.0

    def __call__(self, q: Any, qd: Any, qdd: Any) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        qd = np.asarray(qd, dtype=np.float64)
        band = self.coulomb_band_rad_s
        slip = np.tanh(qd / band) if band > 0.0 else np.sign(qd)
        return (
            self.gravity_nm * np.sin(q - self.gravity_bottom_rad)
            + self.inertia_kg_m2 * np.asarray(qdd, dtype=np.float64)
            + self.coulomb_friction * slip
            + self.viscous_friction * qd
        )

    @classmethod
    def from_servo_joint(cls, joint: Any, *, coulomb_band_rad_s: float = 0.0) -> JointFeedforward:
        """From robot_models' `ServoJoint` (`IntegratedServo[rung].from_part(servo).joint_model(gravity_nm=...,
        gravity_bottom_rad=...).joint`): its inertia and gravity, and its rung's `coulomb_friction` /
        `viscous_friction` terms when the rung has them (0 otherwise). Duck-typed: robot_models is never imported."""
        terms = dict(getattr(joint, "terms", {}) or {})
        return cls(
            inertia_kg_m2=float(joint.inertia_kg_m2),
            gravity_nm=float(joint.gravity_nm),
            gravity_bottom_rad=float(joint.gravity_bottom_rad),
            coulomb_friction=float(terms.get("coulomb_friction", 0.0)),
            viscous_friction=float(terms.get("viscous_friction", 0.0)),
            coulomb_band_rad_s=float(coulomb_band_rad_s),
        )


class ServoFeedforward:
    """`ff(q, qd, qdd) -> tau` straight from a bound robot_models servo rung, physical output N·m: the rung's
    `joint_model(...)` inertia and gravity, plus its own resisting torque `bound.predict(q̇)` (whatever friction the
    rung models: none at M0, Coulomb + viscous at M2, Stribeck at M3...). What driver_moteus
    examples/plot_06_pendulum_end_to_end.py `feedforward_torque` does, as a FeedforwardModel. Pure (the rung is
    data); robot_models is duck-typed, never imported."""

    __slots__ = ("rung", "joint", "inertia_kg_m2", "_predict")

    def __init__(
        self, rung: Any, *, gravity_nm: float = 0.0, gravity_bottom_rad: float = 0.0, load_inertia_kg_m2: float = 0.0
    ) -> None:
        self.rung = rung
        self.joint = rung.joint_model(gravity_nm=float(gravity_nm), gravity_bottom_rad=float(gravity_bottom_rad)).joint
        # WHY a load inertia beside the rung's: a servo's datasheet states its own output inertia only, and
        # `joint_model(**world)` takes the load's gravity but not its inertia; the link is a load fact like gravity
        self.inertia_kg_m2 = float(self.joint.inertia_kg_m2) + float(load_inertia_kg_m2)
        # WHY one float at a time: the rungs' reference model.py is stdlib (sign as (v > 0) - (v < 0)), not numpy
        self._predict = np.vectorize(lambda v: float(np.asarray(rung.predict(float(v))).ravel()[0]), otypes=[float])

    def __call__(self, q: Any, qd: Any, qdd: Any) -> np.ndarray:
        joint = self.joint
        q = np.asarray(q, dtype=np.float64)
        qd = np.asarray(qd, dtype=np.float64)
        return (
            self.inertia_kg_m2 * np.asarray(qdd, dtype=np.float64)
            + joint.gravity_nm * np.sin(q - joint.gravity_bottom_rad)
            + self._predict(qd)
        )

    def __repr__(self) -> str:
        return f"servo_feedforward({getattr(self.rung, 'key', type(self.rung).__name__)})"


def servo_feedforward(
    rung: Any, *, gravity_nm: float = 0.0, gravity_bottom_rad: float = 0.0, load_inertia_kg_m2: float = 0.0
) -> ServoFeedforward:
    """The FeedforwardModel of a bound robot_models servo rung (`IntegratedServo[key].from_part(servo)`) carrying a
    load whose gravity is `gravity_nm`·sin(q − `gravity_bottom_rad`) and whose inertia about the axis is
    `load_inertia_kg_m2`. Physical output N·m."""
    return ServoFeedforward(
        rung, gravity_nm=gravity_nm, gravity_bottom_rad=gravity_bottom_rad, load_inertia_kg_m2=load_inertia_kg_m2
    )


BOARD_NATIVE_FIELDS: tuple[str, ...] = ("stiffness", "damping", "max_effort")
"""ServoCommand torque-unit fields every config here still states in the BOARD's own units (gains and caps read off
moteus, e.g. CAN 11's as-found kp): `to_board_torque` passes them unchanged unless asked (`fields=`)."""


def to_board_torque(command: Any, kt_scale: Any, fields: tuple[str, ...] = ("feedforward_effort",)) -> Any:
    """The driver edge: `command`'s feed-forward in physical output N·m -> the board's own torque.

    `kt_scale` is physical output N·m per board N·m (the true kt over the board's kt belief; scalar or one per joint),
    so each of `fields` is divided by it; everything else passes unchanged. WHY only the feed-forward by default:
    feed-forwards are physical (`FeedforwardModel`), while the gains and caps a command carries are still the board's
    configured numbers (`BOARD_NATIVE_FIELDS`). 1.0 returns `command` itself. A board commanded in current divides
    the result by its kt belief further down."""
    scale = np.asarray(kt_scale, dtype=np.float64)
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError(f"kt_scale must be finite and > 0, got {kt_scale!r}")
    if np.all(scale == 1.0):
        return command
    changes = {
        name: np.asarray(value, dtype=np.float64) / scale for name in fields if (value := getattr(command, name)) is not None
    }
    return command.replace(**changes) if changes else command


# ── the layout ─────────────────────────────────────────────────────────────────────────────────────────────

FeedforwardAt = Literal["trajectory", "none", "plan", "host_reference", "host_measured"]
FeedbackAt = Literal["board", "board_scheduled", "host", "split"]
Interpolation = Literal["tangent", "secant", "secant_mid_ff"]
FEEDFORWARD_AT: tuple[str, ...] = ("trajectory", "none", "plan", "host_reference", "host_measured")
FEEDBACK_AT: tuple[str, ...] = ("board", "board_scheduled", "host", "split")
INTERPOLATIONS: tuple[str, ...] = ("tangent", "secant", "secant_mid_ff")
# placements that evaluate the feed-forward model (the others never call it)
MODEL_FEEDFORWARD_AT: tuple[str, ...] = ("plan", "host_reference", "host_measured")


def _lookahead(value: Any) -> float | tuple[float, ...]:
    """A lookahead as a float, or a tuple of floats (one per joint), each finite and >= 0 s."""
    if np.ndim(value) == 0:
        number = float(value)
        if not (math.isfinite(number) and number >= 0.0):
            raise ValueError(f"lookahead_s must be finite and >= 0 s, got {value!r}")
        return number
    numbers = tuple(float(v) for v in value)
    if not numbers or not all(math.isfinite(v) and v >= 0.0 for v in numbers):
        raise ValueError(f"lookahead_s values must be finite and >= 0 s, got {value!r}")
    return numbers


@dataclass(frozen=True)
class Layout:
    """Where each model is evaluated and how often (CONTRACT §3.2, §4.1).

    - `feedforward_at`: `trajectory` (the trajectory's own effort column, 0 when absent: today's JTC), `none`
      (0), `plan` (ff on every trajectory sample once, at build and at replace_input; the tick samples that
      column), `host_reference` (ff at the sampled reference every tick), `host_measured` (ff at the measured
      position and velocity with the reference acceleration, every tick).
    - `feedback_at`: `board` (position/velocity targets, constant gains from the first sample; no feedback
      model = the board's configured gains), `board_scheduled` (gains(q_ref) every tick), `host` (the whole
      feedback as a
      torque from the measured state, board gains 0), `split` (host spring kp·(q_ref − q), board damper kd).
    - `lookahead_s`: the reference is sampled at clock + lookahead (the bus delay a board-side law lags by);
      one value, or one per joint in the trajectory's joint order (a bus that serves its boards in turn).
    - `interpolation` (§4.1): what the board walks between two commands. `tangent` sends the reference
      velocity at the sample (today's); `secant` sends `(p(s + T) − p(s)) / T`, T the host period, so the
      board's walk lands on the next sample; `secant_mid_ff` also takes the feed-forward from `s + T/2`, the
      middle of the hold.
    """

    feedforward_at: FeedforwardAt = "trajectory"
    feedback_at: FeedbackAt = "board"
    lookahead_s: float | tuple[float, ...] = 0.0
    interpolation: Interpolation = "tangent"

    def __post_init__(self) -> None:
        if self.feedforward_at not in FEEDFORWARD_AT:
            raise ValueError(f"feedforward_at must be one of {FEEDFORWARD_AT}, got {self.feedforward_at!r}")
        if self.feedback_at not in FEEDBACK_AT:
            raise ValueError(f"feedback_at must be one of {FEEDBACK_AT}, got {self.feedback_at!r}")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, got {self.interpolation!r}")
        object.__setattr__(self, "lookahead_s", _lookahead(self.lookahead_s))

    @property
    def per_joint(self) -> bool:
        """Whether the lookahead is given per joint (a tuple), even if every value is the same."""
        return isinstance(self.lookahead_s, tuple)

    def lookaheads(self, joint_count: int) -> np.ndarray:
        """The lookahead of each of `joint_count` joints (s); a tuple of another length raises ValueError."""
        if not self.per_joint:
            return np.full(joint_count, self.lookahead_s)
        if len(self.lookahead_s) != joint_count:
            raise ValueError(
                f"lookahead_s has {len(self.lookahead_s)} values for {joint_count} joints; give one value, "
                "or one per joint in the trajectory's order"
            )
        return np.array(self.lookahead_s, dtype=np.float64)

    @property
    def name(self) -> str:
        """`plan+board` (with `+lookahead=0.008s` or `+lookahead=0.002/0.008s` when set, and `+interp=secant`
        for a non-default interpolation): how diagnostics and pages name it."""
        text = f"{self.feedforward_at}+{self.feedback_at}"
        if self.per_joint and any(self.lookahead_s):
            text += "+lookahead=" + "/".join(f"{v:g}" for v in self.lookahead_s) + "s"
        elif not self.per_joint and self.lookahead_s != 0.0:
            text += f"+lookahead={self.lookahead_s:g}s"
        return text if self.interpolation == "tangent" else f"{text}+interp={self.interpolation}"

    def check(self, feedforward: Any, feedback: Any, joint_count: int | None = None) -> None:
        """Raise ValueError when this layout cannot place these models (CONTRACT §3.2's invalid pairs), or
        when a per-joint lookahead does not have `joint_count` values (§4.1)."""
        if joint_count is not None:
            self.lookaheads(joint_count)
        if self.feedforward_at in MODEL_FEEDFORWARD_AT and feedforward is None:
            raise ValueError(
                f"feedforward_at={self.feedforward_at!r} evaluates a feed-forward model; none was given"
            )
        if feedforward is not None and not callable(feedforward):
            raise TypeError("feedforward must be a function ff(q, qd, qdd) -> tau")
        if feedback is not None and not callable(feedback):
            raise TypeError("feedback must be a function fb(q_ref, qd_ref, q, qd) -> tau")
        if self.feedback_at in ("host", "board_scheduled", "split") and feedback is None:
            raise ValueError(f"feedback_at={self.feedback_at!r} needs a feedback model; none was given")
        if (
            self.feedback_at in ("board", "board_scheduled", "split")
            and feedback is not None
            and not has_gains(feedback)
        ):
            raise ValueError(
                f"feedback_at={self.feedback_at!r} needs a feedback the board can close (with gains(q_ref)); "
                f"{feedback!r} has none, so it can only run on the host"
            )


# ── what the controller is given, and what the driver can do (CONTRACT amendment 5, §5.3) ──────────────────


@dataclass(frozen=True)
class ModelError:
    """How wrong the models handed to a controller are, relative to the plant's truth (the plant never changes).

    Each link's mass and inertia in the model are multiplied by `1 + scale · s_i`, `s_i ∈ {−1, +1}` drawn once per link
    from `seed` (a fixed pattern, so a scenario replays); friction terms by `1 + friction_scale` (default: `scale`).
    `ModelError()` (scale 0) is the nominal model exactly.

    Zach, 2026-11-20: "How good or bad is the feedforward/feedback we are given".
    """

    scale: float = 0.0
    seed: int = 0
    friction_scale: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.scale) and 0.0 <= self.scale < 1.0):
            raise ValueError(f"ModelError.scale must be in [0, 1), got {self.scale!r}")
        if self.friction_scale is not None and not (
            math.isfinite(self.friction_scale) and -1.0 < self.friction_scale
        ):
            raise ValueError(f"ModelError.friction_scale must be > -1, got {self.friction_scale!r}")

    @property
    def is_nominal(self) -> bool:
        return self.scale == 0.0 and not self.friction_scale

    def link_factors(self, count: int) -> np.ndarray:
        """(count,) multipliers for each link's mass and inertia, in the model's body order."""
        if self.scale == 0.0:
            return np.ones(count)
        signs = np.random.default_rng(self.seed).choice((-1.0, 1.0), size=count)
        return 1.0 + self.scale * signs

    @property
    def friction_factor(self) -> float:
        return 1.0 + (self.scale if self.friction_scale is None else self.friction_scale)

    @property
    def label(self) -> str:
        """`ff±10%` (and `fric+20%` when friction is off its own way); `ff exact` for the nominal model."""
        if self.is_nominal:
            return "ff exact"
        text = f"ff±{100 * self.scale:g}%"
        if self.friction_scale is not None and self.friction_scale != self.scale:
            text += f"·fric{100 * self.friction_scale:+g}%"
        return text


@dataclass(frozen=True)
class DriverCaps:
    """What a servo driver can run (CONTRACT §5.3); a config these caps cannot run is never recommended for them."""

    board_pd: bool = True  # closes kp·(q_ref − q) + kd·(qd_ref − qd) itself
    per_tick_gains: bool = True  # takes new kp, kd with every command (board_scheduled)
    feedforward_field: bool = True  # adds a torque the host sends (every model-FF placement)
    max_rate_hz: float = 1000.0  # the fastest the host may command it

    def can_run(self, layout: Layout) -> bool:
        if layout.feedback_at in ("board", "board_scheduled", "split") and not self.board_pd:
            return False
        if layout.feedback_at == "board_scheduled" and not self.per_tick_gains:
            return False
        if layout.feedback_at in ("host", "split") and not self.feedforward_field:
            return False  # host feedback rides in the feed-forward field
        return not (layout.feedforward_at not in ("none",) and not self.feedforward_field)


MOTEUS = DriverCaps()  # mjbots moteus in position mode: all of it (kp_scale / kd_scale per command, feedforward_torque)
