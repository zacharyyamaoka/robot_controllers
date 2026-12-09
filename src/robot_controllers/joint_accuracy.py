"""Joint accuracy: why a joint parks off its target, measured from park errors, and a 1-DOF twin to test the fix.

The recipe this backs is `docs/joint-accuracy-recipe.md`. Two pure pieces and one small simulator:

    from robot_controllers.joint_accuracy import park_signature, JointTruth, BoardLoop, simulate_move

    sig = park_signature(errors_rad, travel_signs, kp_nm_rad=345.7)   # bias vs friction band, from real parks
    sig.kind            # "bias" (one sign whichever way it came in) | "friction" (short along travel) | "on_target"

    truth = JointTruth(inertia_kg_m2=0.13, coulomb_nm=0.42, gravity=lambda q: 5.32 * np.sin(q - 0.37))
    board = BoardLoop(kp_nm_rad=345.7, kd_nm_s_rad=5.69)                # moteus position mode, ki 0
    run = simulate_move(truth, board, q0, q1, move_s=1.2, feedforward=lambda q: ...)
    run.park_error_rad  # measured - target at the end of the settle

WHY the split by approach direction (2026-12-09, J1 of the pilot arm): a PD joint against Coulomb friction stops
SHORT along its travel (error sign = -travel sign, magnitude <= F_c / kp), while a constant torque bias (a wrong
feed-forward, a cable spring, an integrator pinned at its limit) shifts every park the SAME way whichever side it
came from. The median park error of each approach direction gives both at once:

    bias = (median(+travel) + median(-travel)) / 2          band = (median(-travel) - median(+travel)) / 2

and `bias * kp` / `band * kp` are the torques behind them. On 2026-12-08 16-20Z J1 parked +0.32 / +0.42 deg
(both directions the same sign: a bias, 92 % of hovers over 0.25 deg); it was the gravity feed-forward read
in a board frame one rotor turn off (bam_ws cdb093fbf), not friction and not an integrator.

The simulator is deliberately small (numpy, one joint, semi-implicit Euler at the board rate, Karnopp stick):
the board law is moteus position mode, tau = clip(kp*e + kd*ed + ff + i, +-cap) with i += ki*e*dt clamped to
+-ilimit (ilimit 0 = no integrator, the pilot arm's rule). It exists to prove the diagnosis recovers a hidden
truth and that a fix removes the failure before anything flies; the arm-level twin stays in bam_rack_twin.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

BOARD_RATE_HZ = 4000.0
MOTEUS_RAD_PER_REV = 2.0 * math.pi


def per_rev_to_per_rad(value_per_rev: float) -> float:
    """moteus gains are per output revolution (kp N.m/rev, kd N.m.s/rev, ki N.m/(rev.s)); the twin is per rad."""

    return float(value_per_rev) / MOTEUS_RAD_PER_REV


# ---------------------------------------------------------------------------------------------------- diagnosis


@dataclass(frozen=True)
class ParkSignature:
    """What the park errors say. Angles in rad, torques in N.m (board frame: whatever frame kp is in)."""

    bias_rad: float  # the shift every park shares, whichever way it came in
    band_rad: float  # half the gap between the two approach directions: the friction dead band
    bias_nm: float  # bias_rad * kp: the constant torque nobody commands
    coulomb_nm: float  # band_rad * kp: the friction that stops the joint short
    n_plus: int
    n_minus: int
    kind: str  # "bias" | "friction" | "on_target"
    why: str = field(default="", compare=False)


def park_signature(errors_rad: Sequence[float], travel_signs: Sequence[float], *, kp_nm_rad: float,
                   line_rad: float = math.radians(0.25)) -> ParkSignature:
    """Split park errors (measured - target at the end of each move, rad) by the sign of each move's travel.

    ``kind``: ``on_target`` when |bias| + band is inside ``line_rad``; else ``bias`` when |bias| > band (one sign
    for both directions), else ``friction``. Needs at least one park from each direction."""

    errors = np.asarray(errors_rad, dtype=float)
    signs = np.sign(np.asarray(travel_signs, dtype=float))
    if errors.shape != signs.shape:
        raise ValueError(f"{errors.shape} errors against {signs.shape} travel signs")
    plus, minus = errors[signs > 0], errors[signs < 0]
    if plus.size == 0 or minus.size == 0:
        raise ValueError(f"park errors from both directions are needed (+{plus.size} / -{minus.size}): fly wide pans each way")
    m_plus, m_minus = float(np.median(plus)), float(np.median(minus))
    bias = 0.5 * (m_plus + m_minus)
    band = 0.5 * (m_minus - m_plus)
    if abs(bias) + max(band, 0.0) <= line_rad:
        kind = "on_target"
    elif abs(bias) > band:
        kind = "bias"
    else:
        kind = "friction"
    why = (f"+travel median {math.degrees(m_plus):+.3f} deg (n {plus.size}), -travel {math.degrees(m_minus):+.3f} deg "
           f"(n {minus.size}): bias {math.degrees(bias):+.3f} deg = {bias * kp_nm_rad:+.3f} N.m, band {math.degrees(band):.3f} deg "
           f"= {band * kp_nm_rad:.3f} N.m at kp {kp_nm_rad:.1f} N.m/rad")
    return ParkSignature(bias, band, bias * kp_nm_rad, band * kp_nm_rad, int(plus.size), int(minus.size), kind, why)


# ---------------------------------------------------------------------------------------------------- the twin


@dataclass(frozen=True)
class JointTruth:
    """One joint's physics. ``static_nm`` None = ``coulomb_nm`` (no Stribeck step); ``gravity(q)`` is the torque the
    load needs to be HELD at q (the plant feels -gravity(q)); ``disturbance_nm`` a constant extra load."""

    inertia_kg_m2: float
    coulomb_nm: float = 0.0
    static_nm: float | None = None
    viscous_nm_s_rad: float = 0.0
    gravity: Callable[[float], float] | None = None
    disturbance_nm: float = 0.0
    stick_rad_s: float = 1e-4  # Karnopp window: under this speed the joint sticks while the net torque is under static

    @property
    def breakaway_nm(self) -> float:
        return float(self.coulomb_nm if self.static_nm is None else self.static_nm)


@dataclass(frozen=True)
class BoardLoop:
    """moteus position mode in rad units (convert with ``per_rev_to_per_rad``). ``ilimit_nm`` 0 = no integrator."""

    kp_nm_rad: float
    kd_nm_s_rad: float
    ki_nm_rad_s: float = 0.0
    ilimit_nm: float = 0.0
    cap_nm: float = math.inf
    rate_hz: float = BOARD_RATE_HZ


@dataclass(frozen=True)
class MoveRun:
    t: np.ndarray
    q: np.ndarray
    q_ref: np.ndarray
    tau: np.ndarray
    integral: np.ndarray
    park_error_rad: float  # q - q_ref at the end
    integral_end_nm: float
    integral_pinned: bool  # the integral sat on +-ilimit for the last 10 % of the settle


def min_jerk(q0: float, q1: float, move_s: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.clip(t / move_s, 0.0, 1.0)
    shape = 10 * s**3 - 15 * s**4 + 6 * s**5
    dshape = (30 * s**2 - 60 * s**3 + 30 * s**4) / move_s
    dshape = np.where((t >= 0) & (t <= move_s), dshape, 0.0)
    return q0 + (q1 - q0) * shape, (q1 - q0) * dshape


def simulate(truth: JointTruth, board: BoardLoop, q_ref: np.ndarray, qd_ref: np.ndarray, ff_nm: np.ndarray, *,
             q_start: float, qd_start: float = 0.0, integral_start: float = 0.0) -> MoveRun:
    """Play reference arrays sampled at the board rate; returns the run and its end state."""

    dt = 1.0 / board.rate_hz
    n = len(q_ref)
    q, qd, integral = float(q_start), float(qd_start), float(integral_start)
    out_q, out_tau, out_i = np.empty(n), np.empty(n), np.empty(n)
    breakaway = truth.breakaway_nm
    for k in range(n):
        error = q_ref[k] - q
        if board.ilimit_nm > 0.0:
            integral = min(max(integral + board.ki_nm_rad_s * error * dt, -board.ilimit_nm), board.ilimit_nm)
        else:
            integral = 0.0
        tau = board.kp_nm_rad * error + board.kd_nm_s_rad * (qd_ref[k] - qd) + ff_nm[k] + integral
        tau = min(max(tau, -board.cap_nm), board.cap_nm)
        load = truth.disturbance_nm + (-truth.gravity(q) if truth.gravity is not None else 0.0)
        drive = tau + load - truth.viscous_nm_s_rad * qd
        if abs(qd) < truth.stick_rad_s and abs(drive) <= breakaway:
            qd = 0.0  # stuck: static friction takes all of it
        else:
            direction = math.copysign(1.0, qd) if abs(qd) >= truth.stick_rad_s else math.copysign(1.0, drive)
            qdd = (drive - truth.coulomb_nm * direction) / truth.inertia_kg_m2
            new_qd = qd + qdd * dt
            if abs(qd) >= truth.stick_rad_s and new_qd * qd < 0.0:
                new_qd = 0.0  # friction stops it, never reverses it within a step
            qd = new_qd
        q += qd * dt
        out_q[k], out_tau[k], out_i[k] = q, tau, integral
    t = np.arange(n) * dt
    tail = max(1, n // 10)
    pinned = board.ilimit_nm > 0.0 and bool(np.all(np.abs(out_i[-tail:]) >= board.ilimit_nm * (1 - 1e-9)))
    return MoveRun(t, out_q, np.asarray(q_ref, dtype=float), out_tau, out_i, float(out_q[-1] - q_ref[-1]), float(integral), pinned)


def simulate_move(truth: JointTruth, board: BoardLoop, q0: float, q1: float, *, move_s: float, settle_s: float = 0.3,
                  feedforward: Callable[[float], float] | None = None, integral_start: float = 0.0,
                  q_start: float | None = None) -> MoveRun:
    """One min-jerk move q0 -> q1 then a hold, the feed-forward evaluated on the REFERENCE (as the host sends it)."""

    t = np.arange(int(round((move_s + settle_s) * board.rate_hz))) / board.rate_hz
    q_ref, qd_ref = min_jerk(q0, q1, move_s, t)
    ff = np.zeros_like(q_ref) if feedforward is None else np.array([feedforward(float(q)) for q in q_ref])
    return simulate(truth, board, q_ref, qd_ref, ff, q_start=q0 if q_start is None else q_start, integral_start=integral_start)


def replay_commands(truth: JointTruth, board: BoardLoop, t_s: np.ndarray, position_rad: np.ndarray, velocity_rad_s: np.ndarray,
                    feedforward_nm: np.ndarray, *, q_start: float) -> np.ndarray:
    """Replay a host's command log (one row per command: time, position, velocity, feed-forward) through the board
    and the joint; moteus advances the position setpoint by the commanded velocity between commands. Returns the
    joint's position at each log row (compare it with the measured column)."""

    t_s = np.asarray(t_s, dtype=float)
    ts = t_s[0] + np.arange(int((t_s[-1] - t_s[0]) * board.rate_hz) + 1) / board.rate_hz
    row = np.clip(np.searchsorted(t_s, ts, side="right") - 1, 0, len(t_s) - 1)
    since = ts - t_s[row]
    vel = np.asarray(velocity_rad_s, dtype=float)[row]
    run = simulate(truth, board, np.asarray(position_rad, dtype=float)[row] + vel * since, vel,
                   np.asarray(feedforward_nm, dtype=float)[row], q_start=q_start)
    return np.interp(t_s, ts, run.q)


def fit_grid(cost: Callable[..., float], grid: dict[str, Sequence]) -> tuple[dict, float]:
    """Exhaustive search: the grid point (a dict of the names in ``grid``) with the lowest ``cost(**point)``."""

    import itertools

    names = list(grid)
    best, best_cost = None, math.inf
    for values in itertools.product(*(grid[name] for name in names)):
        point = dict(zip(names, values))
        value = float(cost(**point))
        if value < best_cost:
            best, best_cost = point, value
    return best, best_cost


def fit_coulomb_from_parks(band_rad: float, park_band: Callable[[float], float], *, lo_nm: float = 0.0, hi_nm: float = 3.0,
                           iterations: int = 18) -> float:
    """The Coulomb level whose simulated park band (``park_band(coulomb_nm) -> band_rad``, the same pans flown in
    the twin) equals the measured ``band_rad``. Bisection: the band grows with friction. WHY not band x kp: the joint
    stops anywhere inside its dead band, so band x kp is only a lower bound on the friction."""

    for _ in range(iterations):
        mid = 0.5 * (lo_nm + hi_nm)
        if park_band(mid) < band_rad:
            lo_nm = mid
        else:
            hi_nm = mid
    return 0.5 * (lo_nm + hi_nm)


def park_sequence(truth: JointTruth, board: BoardLoop, targets: Sequence[float], *, move_s: float, settle_s: float = 0.3,
                  feedforward: Callable[[float], float] | None = None, start: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Fly target to target (each leg starts where the last one parked, integral carried); returns the park errors and
    each leg's travel sign - ``park_signature``'s inputs."""

    errors, signs = [], []
    q_meas, q_cmd, integral = float(start), float(start), 0.0
    for target in targets:
        run = simulate_move(truth, board, q_cmd, float(target), move_s=move_s, settle_s=settle_s, feedforward=feedforward,
                            integral_start=integral, q_start=q_meas)
        errors.append(run.park_error_rad)
        signs.append(math.copysign(1.0, float(target) - q_cmd))
        q_meas, q_cmd, integral = float(run.q[-1]), float(target), run.integral_end_nm
    return np.array(errors), np.array(signs)
