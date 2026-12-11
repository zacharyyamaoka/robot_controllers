"""BAM's five-bar arm (bam_fb_v2) as a twin: a closed-chain MuJoCo plant behind the moteus board model, its
closed-chain models and its fixed targets (CONTRACT amendment 5, §5.8).

    from robot_controllers.bench.fivebar import fivebar_feedforward, fivebar_targets
    ff = fivebar_feedforward("rigid_body")       # (6,) -> (6,), (N, 6) -> (N, 6): the six drives' torques
    targets = {t.id: t for t in fivebar_targets()}   # path@slow|nominal|fast, calibration, collision
    log = run_episode(layout_spec(..., arm="bam_fivebar"), targets["bam_fivebar/path@nominal"].rung())

Zach, 2026-11-20: "we want to test in SIM so you can baseline in UR5e to start. and then we want to do on like
bam 5bar Sim and real".

- **Model.** `models/bam_fb_v2_bare.xml`: bam_pid_tunning's `reduced_mjcf()` output byte for byte (bundle
  09374d7, every geom removed; provenance in `bam_fb_v2_bare.json`). Six drives j1 j2 c1 w1 w2 w3 = revolute_3
  / 6 / 7 / 11 / 14 / 17 (CAN 11-16); the elbow revolute_8 and the coupler revolute_34 are the loop's passive
  hinges, closed by its one `connect`. On load the claw hinge (revolute_5) is removed: the claw rides welded
  shut, as bam_arm_fb_sim and arm_motion_bench hold it, so the plant has the six drives and nothing that
  flops.
- **Truth** (`FivebarTruth`, bam_pid_tunning `bam_fb_v2.py` DRIVES): per drive armature, Coulomb (MuJoCo
  frictionloss, it sticks: solref 0.002 and 5 noslip passes as ArmSim) and viscous damping; the closure
  stiffened as ArmSim does (solref 0.002, solimp 0.9999 0.99999). 4 kHz physics, the boards' rate.
- **Boards.** The gains and caps the real arm ran (`fivebar_board_config`, fullarm_jtc run
  run_jtc-20261121T021137Z): the as-found moteus gains (kp 200 / 144 / 200, kd 4 / 8 / 4 on the five-bar, kp
  75 / kd 0.75 on the wrist, N·m per output rev, ÷ 2π to the bench's N·m/rad as bam_pid_tunning's
  `Gains.from_moteus`) × the scales fullarm_jtc sent with every command (j1 ×14 / ×16.8, j2 and c1 ×2.5 / ×4,
  the wrist ×4 / ×5.33, ×4.55, ×2.71); caps 17.984 N·m on j2 and c1 (the run's raised caps), 12.5 N·m on j1, 2
  A × 0.5087 N·m/A = 1.0174 N·m on the wrist. `as_found_board_config` keeps the boards as found. Encoder
  163840 counts/rev (2^14 at the rotor through the 10:1), velocity filter 400 Hz, one 4 kHz tick of encoder
  delay (bam_fb_v2.py JMC_LOOP / GIM_LOOP); the integrator is not modelled (the run sent ilimit 0). The bus:
  the bench's default 5.5 ms down, 1.5 ms up (bam_fivebar RACK_BOARD) is the twin's nominal.
- **Feed-forward** (`fivebar_feedforward(name, model_error)`, pure): closed-chain inverse dynamics on the six
  drives. For a drive state (q, qd, qdd) the passive hinges are solved onto the loop (`_Chain.close`, below),
  their velocities and accelerations follow from the loop constraint (S, the selection, and the constraint's
  velocity-product term), MuJoCo's `mj_inverse` on a private constraint-free copy gives the tree's generalized
  forces for that closure-consistent motion, and the drives' torques are their projection τ = Sᵀ·qfrc_inverse.
  `gravity` (qd = qdd = 0), `rigid_body` (+ inertia, Coriolis, viscous), `rigid_body_coulomb` (+
  Coulomb·tanh(qd / 0.01)).
- **Mass matrix** (`fivebar_mass_matrix`): the closed chain's inertia on the drives, Sᵀ·M·S.
- **Contact and the gears** (amendment 9, §9.3-9.4): a still belt, an item and a post (`FivebarContact`), the
  arm's contact geoms from the description's collision primitives (`arm_contact_geoms`, the claw's tip one
  sphere), every pair calibrated in N/m; the gear torque per drive every step; `FIVEBAR_GEAR_RATINGS` from
  robotparts.
- **The nominal model is the twin's own links and drives** (armature, viscous, Coulomb), as the UR5e's is:
  `ModelError` is then the whole of what the controller gets wrong. bam_pid_tunning's own nominal uses the
  description's 0.0058 kg·m² armature on J2 and C1 (truth 0.0052 / 0.0050), a smaller error of the same kind.

The loop closure (`_Chain`): in the five-bar's plane every loop hinge is parallel, so the cut point on L2
circles the elbow hinge and the one on C2 circles the coupler hinge; the loop closes where the two circles
meet, two points, one per assembly. Each is a starting guess for a Gauss-Newton solve on the connect residual
over the two passive hinges, and the answer is the one on the working assembly (the export pose's: the sign of
the passive Jacobian's in-plane determinant). WHY analytic first (arm_motion_bench robots/bam_fb.py `Loop`,
160-235): Newton from the export pose lands on the other assembly for about a third of the reachable drive
set, and which third flips with sub-degree changes. WHY it is pure: the guess depends on the drives alone, so
equal inputs give equal outputs, never a warm start's.
"""

from __future__ import annotations

import functools
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from robot_controllers.bench.arm import ContactCalibration
from robot_controllers.bench.arms import ArmSpec, register
from robot_controllers.bench.board import BoardConfig
from robot_controllers.bench.plant import PREROLL_S, TIME_TOLERANCE_S, ServoPlant
from robot_controllers.bench.types import HostTiming, Scene
from robot_controllers.metrics.gear import GearRating
from robot_controllers.models import ModelError

ARM_NAME = "bam_fivebar"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "bam_fb_v2_bare.xml"
FIVEBAR_JOINTS: tuple[str, ...] = ("j1", "j2", "c1", "w1", "w2", "w3")
MJCF_JOINTS: tuple[str, ...] = (
    "revolute_3",
    "revolute_6",
    "revolute_7",
    "revolute_11",
    "revolute_14",
    "revolute_17",
)
CAN_IDS: tuple[int, ...] = (11, 12, 13, 14, 15, 16)
PASSIVE_JOINTS: tuple[str, str] = (
    "revolute_8",
    "revolute_34",
)  # the elbow (l1 -> l2) and the coupler (c1 -> c2)
CLAW_JOINT = "revolute_5"
TOOL_SITE = "tool"  # reduced_mjcf's site at the claw body's origin
# WHY the vendored model's own home (its `home` keyframe = bam_pid_tunning bam_fb_v2.py:55-57 HOME_DEG, gate
# 1's "above (from park)" stop, proven clear of both self-collision rules), not arm_motion_bench's station
# home (robots/bam_fb.py:59, where its tapes start): the targets start from their own tape's first sample
# whatever home is, and a pose 10 deg out from the station home in j2 / c1 (the acceptance hold) needs 14.5
# N.m of J2 gravity against its 12.5 N.m cap (measured 2026-11-20: the loop's transmission halves there),
# where the same offsets from this home need 6.5 N.m (0.52 of the cap). The claw is welded shut here (0), not
# at the keyframe's 38.5 deg.
FIVEBAR_HOME_Q: tuple[float, ...] = tuple(
    math.radians(degrees) for degrees in (0.0, 18.85, 40.91, 27.61, 90.0, 0.0)
)
# arm_motion_bench's station home (robots/bam_fb.py:59): every bam_fb tape, dev000 included, starts and ends
# here
STATION_HOME_Q: tuple[float, ...] = (
    0.02352648644982546,
    0.7011585996259065,
    0.9565127140169948,
    0.4141484027007757,
    1.547269840341145,
    9.01198379919866e-13,
)
MOTEUS_RAD_PER_REV = (
    2.0 * math.pi
)  # moteus kp is N·m per output revolution: kp_rad = kp_moteus / 2π (Gains.from_moteus)
COULOMB_SMOOTHING_RAD_S = (
    0.01  # rigid_body_coulomb = ... + Coulomb · tanh(qd / 0.01 rad/s), as the UR5e and the planar arm
)
FEEDFORWARD_NAMES: tuple[str, ...] = ("gravity", "rigid_body", "rigid_body_coulomb")
# WHY these (bam_pid_tunning plants/mujoco_arm.py:57-65, measured there on this five-bar 2026-10-25): a 2 ms
# friction constraint and noslip keep a stuck drive stuck as the rack's do; the default closure regularisation
# read the crank 18 % lighter than the rigid linkage, (0.9999, 0.99999) within 0.3 %, closed to ~10 um through
# a 0.25 rad move.
FRICTION_SOLREF = (0.002, 1.0)
NOSLIP_ITERATIONS = 5
CLOSURE_SOLREF = (0.002, 1.0)
CLOSURE_SOLIMP = (0.9999, 0.99999, 0.001, 0.5, 2.0)
CLOSURE_TOLERANCE_M = 1e-12
CLOSURE_ITERATIONS = 30
VELOCITY_PRODUCT_STEP_RAD = 1e-6  # the central difference of the loop Jacobian along qd: a 1 urad step


@dataclass(frozen=True)
class FivebarTruth:
    """The twin's hidden per-drive truth, j1 j2 c1 w1 w2 w3 (bam_pid_tunning plants/bam_fb_v2.py
    DRIVES:97-139), and the boards as found (`as_found_moteus`, moteus units)."""

    # J1: the description (no pan twin on this mount) and rack_truths can11's friction; J2 / C1:
    # rack_truths.TWIN_SEEDED_PLL can12 / can13 (round 10); W1-W3: bam_ur_wrist_coverage refit_rig it5 (CAN
    # 14-16)
    armature_kg_m2: tuple[float, ...] = (0.0058, 0.0052156, 0.004959, 0.001, 0.001347, 0.001111)
    coulomb_nm: tuple[float, ...] = (0.70, 0.593149, 0.621496, 0.0413, 0.065646, 0.061131)
    viscous_nm_s_rad: tuple[float, ...] = (0.08, 0.14375, 0.140625, 0.0, 0.000448, 0.0)
    # the five-bar's JMC 60ASM400 + AD60 10:1 at 12.5 N.m; the wrist's GIM4305-10 at 2 A x 0.5087 N.m/A
    # (bam_fb_v2.py:73)
    torque_cap_nm: tuple[float, ...] = (12.5, 12.5, 12.5, 1.0174, 1.0174, 1.0174)
    # the boards' live servo.pid_position (N.m/rev, N.m.s/rev; the rack read 2026-11-10/13): five-bar kp 200 /
    # 144 / 200, kd 4 / 8 / 4; the wrist kp 75 / kd 0.75 since the rack owner's never-limp runners
    # (bam_fb_v2.py docstring)
    kp_moteus: tuple[float, ...] = (200.0, 144.0, 200.0, 75.0, 75.0, 75.0)
    kd_moteus: tuple[float, ...] = (4.0, 8.0, 4.0, 0.75, 0.75, 0.75)
    encoder_counts_per_rev: int = 163840  # JMC_LOOP / GIM_LOOP (bam_fb_v2.py:69-72)
    velocity_filter_hz: float = 400.0
    encoder_delay_s: float = 0.00025  # one 4 kHz tick (bam_fb_v2.py:66-68 says why not the host delay)
    gear_ratio: float = 10.0  # every drive; the board's frame is the output's, so nothing here reads it
    physics_dt_s: float = 0.00025  # 4 kHz, the boards' rate


FIVEBAR_TRUTH = FivebarTruth()


# ── the MuJoCo model ───────────────────────────────────────────────────────────────────────────────────────


def _link_factors(model: Any, model_error: ModelError | None) -> dict[str, float]:
    """Each body's mass/inertia factor: a body that carries a joint is a link (model order, `link_factors`); a
    body without one rides with its nearest jointed ancestor (the welded claw with hard_stop_3); the base is
    never scaled."""
    import mujoco

    links = [b for b in range(model.nbody) if model.body_jntnum[b] > 0]
    factors = (
        np.ones(len(links))
        if model_error is None
        else np.asarray(model_error.link_factors(len(links)), dtype=float)
    )
    by_link = dict(zip(links, factors.tolist(), strict=True))
    out: dict[str, float] = {}
    for body in range(1, model.nbody):
        ancestor = body
        while ancestor > 0 and ancestor not in by_link:
            ancestor = int(model.body_parentid[ancestor])
        out[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)] = by_link.get(ancestor, 1.0)
    return out


def load_model(
    *,
    payload_kg: float = 0.0,
    nominal: bool = False,
    model_error: ModelError | None = None,
    truth: FivebarTruth = FIVEBAR_TRUTH,
    articulated_claw: bool = False,
) -> Any:
    """A fresh MjModel of the vendored five-bar: the claw welded unless articulated_claw is set, the closure stiffened, the drives'
    truth.

    `nominal`: the controller's private copy, constraints disabled (mj_inverse must not fold the loop's own
    force or a friction constraint into its answer: kin.py:190-201), no frictionloss, `model_error` applied to
    its links (mass and inertia) and its damping. The plant (`nominal=False`) carries frictionloss with noslip
    and an optional point payload at the tool site; it never takes a model error.
    """
    import mujoco

    spec = _model_spec(payload_kg=payload_kg, nominal=nominal, model_error=model_error, truth=truth, articulated_claw=articulated_claw)
    model = spec.compile()
    if nominal:
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    return model


def _model_spec(
    *,
    payload_kg: float = 0.0,
    nominal: bool = False,
    model_error: ModelError | None = None,
    truth: FivebarTruth = FIVEBAR_TRUTH,
    articulated_claw: bool = False,
) -> Any:
    """The MjSpec `load_model` compiles (amendment 9: the contact plant adds its geoms and pairs to it)."""
    import mujoco

    if model_error is not None and not nominal:
        raise ValueError("ModelError changes what the controller is told, never the plant")
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    if not articulated_claw:
        spec.delete(spec.joint(CLAW_JOINT))
    for key in list(spec.keys):
        spec.delete(key)  # the 9-joint home keyframe no longer fits
    spec.option.timestep = truth.physics_dt_s
    friction = 1.0 if model_error is None else float(model_error.friction_factor)
    for name, armature, coulomb, viscous in zip(
        MJCF_JOINTS, truth.armature_kg_m2, truth.coulomb_nm, truth.viscous_nm_s_rad, strict=True
    ):
        joint = spec.joint(name)
        # WHY on the spec, not the compiled model: MuJoCo bakes a lone body's dof mass at compile time
        # (mujoco_arm.py:158-159)
        joint.armature = armature
        # WHY a 3-vector: MuJoCo 3.11's joint damping is a polynomial in qd; only the linear term is set
        joint.damping = [viscous * friction, 0.0, 0.0]
        joint.frictionloss = 0.0 if nominal else coulomb
        if not nominal:
            joint.solref_friction = FRICTION_SOLREF
    if model_error is not None:
        for name in PASSIVE_JOINTS:
            spec.joint(name).damping = [float(spec.joint(name).damping[0]) * friction, 0.0, 0.0]
    for equality in spec.equalities:
        equality.solref = CLOSURE_SOLREF
        equality.solimp = CLOSURE_SOLIMP
    if not nominal:
        spec.option.noslip_iterations = NOSLIP_ITERATIONS
    payload = float(payload_kg)
    if payload and nominal:
        raise ValueError("the nominal model carries no payload: the controller does not know it")
    if payload:
        site = spec.site(TOOL_SITE)
        # WHY a child body at the tool site (as the UR5e's payload): a point mass where it is held, the
        # vendored link's own inertials untouched (the diaginertia only satisfies MuJoCo's body-inertia check)
        body = site.parent.add_body(name="payload", pos=list(site.pos))
        body.mass = payload
        body.inertia = [1e-9, 1e-9, 1e-9]
        body.explicitinertial = True
    if model_error is not None and not model_error.is_nominal:
        factors = _link_factors(spec.compile(), model_error)
        for body in spec.bodies:
            factor = factors.get(body.name, 1.0)
            if factor != 1.0:
                body.mass = body.mass * factor
                body.inertia = [value * factor for value in body.inertia]
    return spec


@functools.lru_cache(maxsize=8)
def _plant_model(payload_kg: float, truth: FivebarTruth, articulated_claw: bool = False) -> Any:
    # models are immutable once built; MjData is per episode
    return load_model(payload_kg=payload_kg, truth=truth, articulated_claw=articulated_claw)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class _Chain:
    """The closed chain's kinematics on one model and a scratch MjData: the loop closed from the drives, the
    selection S (nv x 6) and the loop constraint's velocity-product term. Every call poses its own data from
    its arguments."""

    def __init__(self, model: Any) -> None:
        import mujoco

        self._mujoco = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        if model.nq != model.nv:
            raise ValueError("the five-bar's chain expects hinges only (qpos and qvel indexed alike)")
        ids = [model.joint(name).id for name in MJCF_JOINTS]
        self.act = np.array([int(model.jnt_dofadr[j]) for j in ids])
        self.elbow, self.coupler = (model.joint(name).id for name in PASSIVE_JOINTS)
        self.passive = np.array([int(model.jnt_dofadr[self.elbow]), int(model.jnt_dofadr[self.coupler])])
        connects = [e for e in range(model.neq) if model.eq_type[e] == mujoco.mjtEq.mjEQ_CONNECT]
        if len(connects) != 1:
            raise ValueError(f"the five-bar has one loop closure, found {len(connects)} connects")
        eq = connects[0]
        bodies = (int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq]))
        anchors = (model.eq_data[eq, 0:3].copy(), model.eq_data[eq, 3:6].copy())
        self.b1, self.b2 = bodies
        self.a1, self.a2 = anchors
        elbow_body, coupler_body = int(model.jnt_bodyid[self.elbow]), int(model.jnt_bodyid[self.coupler])
        if set(bodies) != {elbow_body, coupler_body}:
            raise ValueError("the loop's cut is not between the elbow's and the coupler's links")
        side = {bodies[0]: anchors[0], bodies[1]: anchors[1]}
        self.l2_body, self.l2_anchor = elbow_body, side[elbow_body]
        self.c2_body, self.c2_anchor = coupler_body, side[coupler_body]
        self._jac1 = np.zeros((3, model.nv))
        self._jac2 = np.zeros((3, model.nv))
        self.qpos0 = model.qpos0.copy()
        self._pose(self.qpos0, com=True)
        self.working_branch = self._branch()

    # ── posing ─────────────────────────────────────────────────────────────────────────────────────────────

    def _pose(self, qpos: np.ndarray, *, com: bool) -> None:
        self.data.qpos[:] = qpos
        self._mujoco.mj_kinematics(self.model, self.data)
        if com:
            self._mujoco.mj_comPos(self.model, self.data)

    def _point(self, body: int, anchor: np.ndarray) -> np.ndarray:
        data = self.data
        return data.xpos[body] + data.xmat[body].reshape(3, 3) @ anchor

    def residual(self) -> np.ndarray:
        """The cut's gap (m, world) at the posed data: the point on body1 minus the point on body2."""
        return self._point(self.b1, self.a1) - self._point(self.b2, self.a2)

    def jacobian(self) -> np.ndarray:
        """d residual / d qvel (3 x nv) at the posed data (needs mj_comPos)."""
        mujoco = self._mujoco
        mujoco.mj_jac(self.model, self.data, self._jac1, None, self._point(self.b1, self.a1), self.b1)
        mujoco.mj_jac(self.model, self.data, self._jac2, None, self._point(self.b2, self.a2), self.b2)
        return self._jac1 - self._jac2

    def _plane(self) -> np.ndarray:
        normal = self.data.xaxis[self.elbow].copy()
        normal /= np.linalg.norm(normal)
        first = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
        first /= np.linalg.norm(first)
        return np.vstack([first, np.cross(normal, first)])

    def _branch(self) -> float:
        """The assembly the posed loop is on: the sign of the passive Jacobian's in-plane determinant."""
        return float(np.sign(np.linalg.det(self._plane() @ self.jacobian()[:, self.passive])))

    # ── the loop ───────────────────────────────────────────────────────────────────────────────────────────

    def close(self, drives: Any) -> np.ndarray:
        """Full qpos with the drives at `drives` (rad, j1 j2 c1 w1 w2 w3) and the passive hinges on the loop,
        on the working assembly; the data is left posed there (kinematics and com). ValueError where the loop
        cannot close."""
        start = self.qpos0.copy()
        start[self.act] = np.asarray(drives, dtype=float)
        self._pose(start, com=False)
        data = self.data
        basis = self._plane()
        normal = data.xaxis[self.elbow] / np.linalg.norm(data.xaxis[self.elbow])
        elbow, coupler = basis @ data.xanchor[self.elbow], basis @ data.xanchor[self.coupler]
        on_l2 = basis @ self._point(self.l2_body, self.l2_anchor)
        on_c2 = basis @ self._point(self.c2_body, self.c2_anchor)
        coupler_sign = float(np.sign(data.xaxis[self.coupler] @ normal))
        reach_l2, reach_c2 = float(np.linalg.norm(on_l2 - elbow)), float(np.linalg.norm(on_c2 - coupler))
        span = float(np.linalg.norm(coupler - elbow))
        if span < 1e-9 or span > reach_l2 + reach_c2 or span < abs(reach_l2 - reach_c2):
            raise ValueError(
                "bam_fivebar: the loop does not close at "
                f"{np.round(np.degrees(start[self.act]), 3).tolist()} deg"
            )
        along = (span**2 + reach_l2**2 - reach_c2**2) / (2.0 * span)
        height = math.sqrt(max(reach_l2**2 - along**2, 0.0))
        direction = (coupler - elbow) / span
        across = np.array([-direction[1], direction[0]])

        def angle(vector: np.ndarray) -> float:
            return math.atan2(float(vector[1]), float(vector[0]))

        for side in (1.0, -1.0):
            meet = elbow + along * direction + side * height * across
            guess = start.copy()
            guess[self.passive[0]] += _wrap(angle(meet - elbow) - angle(on_l2 - elbow))
            guess[self.passive[1]] += coupler_sign * _wrap(angle(meet - coupler) - angle(on_c2 - coupler))
            qpos, gap = self._newton(guess)
            if gap <= 1e-9 and self._branch() == self.working_branch:
                return qpos
        raise ValueError(
            f"bam_fivebar: near a fold at {np.round(np.degrees(start[self.act]), 3).tolist()} deg"
        )

    def _newton(self, qpos: np.ndarray) -> tuple[np.ndarray, float]:
        """Gauss-Newton on the cut's gap over the passive hinges (kin.py:91-114); leaves the data posed."""
        qpos = qpos.copy()
        gap = math.inf
        for _ in range(CLOSURE_ITERATIONS):
            self._pose(qpos, com=True)
            residual = self.residual()
            gap = float(np.linalg.norm(residual))
            if gap < CLOSURE_TOLERANCE_M:
                break
            step = np.linalg.lstsq(self.jacobian()[:, self.passive], -residual, rcond=None)[0]
            qpos[self.passive] += step
        self._pose(qpos, com=True)
        return qpos, gap

    def selection(self) -> np.ndarray:
        """S (nv x 6) at the posed data: joint velocities of the closed chain per unit drive velocity
        (kin.py:116-130; the passive rows from the loop constraint, Jc_p qd_p = -Jc_a qd_a)."""
        jacobian = self.jacobian()
        out = np.zeros((self.model.nv, len(self.act)))
        out[self.act, np.arange(len(self.act))] = 1.0
        out[self.passive, :] = np.linalg.lstsq(jacobian[:, self.passive], -jacobian[:, self.act], rcond=None)[
            0
        ]
        return out

    def velocity_product(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        """(d Jc / dt) qvel (3,): the loop's acceleration at zero qacc, by a central difference of Jc along
        qvel. Poses the data away from qpos: the caller re-poses."""
        speed = float(np.linalg.norm(qvel))
        if speed == 0.0:
            return np.zeros(3)
        step = VELOCITY_PRODUCT_STEP_RAD / speed
        self._pose(qpos + step * qvel, com=True)
        ahead = self.jacobian()
        self._pose(qpos - step * qvel, com=True)
        behind = self.jacobian()
        return (ahead - behind) @ qvel / (2.0 * step)

    def state(self, q: Any, qd: Any, qdd: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(qpos, qvel, qacc, S) of the whole tree for one drive state, closure-consistent to second order."""
        qpos = self.close(q)
        selection = self.selection()
        qvel = selection @ np.asarray(qd, dtype=float)
        jacobian = self.jacobian()
        bias = self.velocity_product(qpos, qvel)
        qacc = np.zeros(self.model.nv)
        qacc[self.act] = np.asarray(qdd, dtype=float)
        rhs = -(jacobian[:, self.act] @ qacc[self.act] + bias)
        qacc[self.passive] = np.linalg.lstsq(jacobian[:, self.passive], rhs, rcond=None)[0]
        self._pose(qpos, com=True)
        return qpos, qvel, qacc, selection


# ── the models (pure functions of their inputs) ────────────────────────────────────────────────────────────


class _Private:
    """A private nominal model, its chain and the Coulomb vector the controller is told: what makes each
    five-bar model function pure from the outside. Built on first use; never pickled."""

    __slots__ = ("model", "chain", "coulomb")

    def __init__(self, model_error: ModelError | None) -> None:
        self.model = load_model(nominal=True, model_error=model_error)
        self.chain = _Chain(self.model)
        friction = 1.0 if model_error is None else float(model_error.friction_factor)
        self.coulomb = np.asarray(FIVEBAR_TRUTH.coulomb_nm, dtype=float) * friction


def _nominal(model_error: ModelError | None) -> ModelError | None:
    return None if model_error is None or model_error.is_nominal else model_error


def _rows(q: Any, qd: Any, qdd: Any) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    single = np.ndim(q) == 1
    q, qd, qdd = (np.atleast_2d(np.asarray(v, dtype=np.float64)) for v in (q, qd, qdd))
    return single, q, qd, qdd


class _Lazy:
    __slots__ = ("model_error", "_private")

    def __init__(self, model_error: ModelError | None) -> None:
        self.model_error = _nominal(model_error)
        self._private: _Private | None = None

    def private(self) -> _Private:
        if self._private is None:
            self._private = _Private(self.model_error)
        return self._private

    def __getstate__(self) -> dict[str, Any]:
        return {"model_error": self.model_error}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.model_error = state["model_error"]
        self._private = None


class FivebarFeedforward(_Lazy):
    """`ff(q, qd, qdd) -> tau` on the six drives: (6,) -> (6,), (N, 6) -> (N, 6). Pure; closed-chain
    `mj_inverse` on a private constraint-free nominal model projected through S (`gravity` with qd and qdd
    zero)."""

    __slots__ = ("name",)

    def __init__(self, name: str, model_error: ModelError | None = None) -> None:
        if name not in FEEDFORWARD_NAMES:
            raise ValueError(f"unknown five-bar feed-forward {name!r}; known: {FEEDFORWARD_NAMES}")
        super().__init__(model_error)
        self.name = name

    def __call__(self, q: Any, qd: Any, qdd: Any) -> np.ndarray:
        import mujoco

        private = self.private()
        model, chain = private.model, private.chain
        data = chain.data
        single, q, qd, qdd = _rows(q, qd, qdd)
        out = np.empty((q.shape[0], len(MJCF_JOINTS)))
        gravity_only = self.name == "gravity"
        zero = np.zeros(len(MJCF_JOINTS))
        for row in range(q.shape[0]):
            if gravity_only:
                qpos, qvel, qacc, selection = chain.state(q[row], zero, zero)
            else:
                qpos, qvel, qacc, selection = chain.state(q[row], qd[row], qdd[row])
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            data.qacc[:] = qacc
            mujoco.mj_inverse(model, data)
            out[row] = selection.T @ data.qfrc_inverse
        if self.name == "rigid_body_coulomb":
            out = out + private.coulomb * np.tanh(qd / COULOMB_SMOOTHING_RAD_S)
        return out[0] if single else out

    def __getstate__(self) -> dict[str, Any]:
        return {"model_error": self.model_error, "name": self.name}

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self.name = state["name"]

    def __repr__(self) -> str:
        error = "" if self.model_error is None else f", {self.model_error!r}"
        return f"fivebar_feedforward({self.name!r}{error})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FivebarFeedforward) and (other.name, other.model_error) == (
            self.name,
            self.model_error,
        )

    def __hash__(self) -> int:
        return hash(("fivebar_feedforward", self.name, self.model_error))


class FivebarMassMatrix(_Lazy):
    """`mass(q) -> M(q)`: the closed chain's inertia on the six drives, Sᵀ·M·S, armature included: (6,) -> (6,
    6), (N, 6) -> (N, 6, 6). Pure."""

    __slots__ = ()

    def __call__(self, q: Any) -> np.ndarray:
        import mujoco

        private = self.private()
        model, chain = private.model, private.chain
        q = np.asarray(q, dtype=np.float64)
        rows = np.atleast_2d(q)
        out = np.zeros((rows.shape[0], len(MJCF_JOINTS), len(MJCF_JOINTS)))
        full = np.zeros((model.nv, model.nv))
        for row in range(rows.shape[0]):
            chain.close(rows[row])
            selection = chain.selection()
            # the position stage only (as the UR5e's): close() left kinematics and com; composite inertias,
            # then M
            mujoco.mj_crb(model, chain.data)
            mujoco.mj_fullM(model, chain.data, full)
            out[row] = selection.T @ full @ selection
        return out[0] if q.ndim == 1 else out

    def __repr__(self) -> str:
        return (
            "fivebar_mass_matrix()"
            if self.model_error is None
            else f"fivebar_mass_matrix({self.model_error!r})"
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FivebarMassMatrix) and other.model_error == self.model_error

    def __hash__(self) -> int:
        return hash(("fivebar_mass_matrix", self.model_error))


def fivebar_feedforward(terms: str, model_error: ModelError | None = None) -> FivebarFeedforward:
    """The five-bar feed-forward named `terms` (`gravity`, `rigid_body`, `rigid_body_coulomb`) on a model
    `model_error` away from the twin; None and `ModelError()` are the nominal model exactly."""
    return FivebarFeedforward(terms, model_error)


def fivebar_mass_matrix(model_error: ModelError | None = None) -> FivebarMassMatrix:
    """The closed chain's inertia on the six drives, M_act(q) = Sᵀ M(q) S, on a model `model_error` away from
    the twin."""
    return FivebarMassMatrix(model_error)


@functools.lru_cache(maxsize=1)
def _kinematics() -> _Chain:
    return _Chain(load_model(nominal=True))


def tool_position(q: Any) -> np.ndarray:
    """The tool site's world position (m) from the six drives, the loop closed (encoder FK): (6,) -> (3,), (N,
    6) -> (N, 3)."""
    chain = _kinematics()
    site = chain.model.site(TOOL_SITE).id
    q = np.asarray(q, dtype=np.float64)
    rows = np.atleast_2d(q)
    out = np.empty((rows.shape[0], 3))
    for row in range(rows.shape[0]):
        chain.close(rows[row])
        out[row] = chain.data.site_xpos[site]
    return out[0] if q.ndim == 1 else out


def closed_qpos(q: Any) -> np.ndarray:
    """The full model qpos (the drives and the two passive hinges) for six drive angles, loop closed."""
    return _kinematics().close(q).copy()


# ── the boards ─────────────────────────────────────────────────────────────────────────────────────────────


# WHY the twin's nominal boards are the gains the real arm ran, not as found (dispatcher, 2026-11-20): the
# grade is checked against real runs, so the twin runs what the real arm runs, and as found J2 has ~1.3 Hz of
# bandwidth, which no real run uses. The run of record is DEPLOYED_REPORT, its `gains` block: fullarm_jtc sent
# each command with these kp / kd scales on the boards' as-found gains (j1 its own; j2 / c1 the five-bar
# drives'; w1-w3 the wrist's, wrist_gains.WRIST_TARGET_GAINS 300 N.m/rev and kd 4.0 / 3.41 / 2.03 against the
# read-back 75 / 0.75), ilimit 0, and raised the j2 / c1 caps to 17.984 N.m (`cap_nm` for CAN 12 / 13); j1 and
# the wrist keep DRIVES' torque_limit_nm.
DEPLOYED_RUN = "run_jtc-20261121T021137Z-3610132"
DEPLOYED_REPORT = (
    "/home/bam/arm_motion_bench/outputs/runs_real/bam_fb/fullarm_jtc_model_ff_la_restload/workspace-v2/dev/"
    f"{DEPLOYED_RUN}/report.json"
)
DEPLOYED_KP_SCALE: tuple[float, ...] = (14.0, 2.5, 2.5, 4.0, 4.0, 4.0)
DEPLOYED_KD_SCALE: tuple[float, ...] = (
    16.8,
    4.0,
    4.0,
    5.333333333333333,
    4.546666666666667,
    2.7066666666666666,
)
DEPLOYED_CAP_NM: tuple[float, ...] = (12.5, 17.984, 17.984, 1.0174, 1.0174, 1.0174)


def _board(kp_scale: tuple[float, ...], kd_scale: tuple[float, ...], caps: tuple[float, ...]) -> BoardConfig:
    truth = FIVEBAR_TRUTH
    return BoardConfig(
        kp_nm_rad=tuple(kp / MOTEUS_RAD_PER_REV * k for kp, k in zip(truth.kp_moteus, kp_scale, strict=True)),
        kd_nm_s_rad=tuple(
            kd / MOTEUS_RAD_PER_REV * k for kd, k in zip(truth.kd_moteus, kd_scale, strict=True)
        ),
        torque_cap_nm=caps,
        rate_hz=1.0 / truth.physics_dt_s,
        encoder_delay_s=truth.encoder_delay_s,
        velocity_filter_hz=truth.velocity_filter_hz,
        encoder_counts_per_rev=truth.encoder_counts_per_rev,
    )


@functools.lru_cache(maxsize=1)
def as_found_board_config() -> BoardConfig:
    """The five-bar's boards as found (bam_pid_tunning DRIVES): kp, kd from moteus units (per output rev) to
    N·m/rad, DRIVES' caps, encoder 163840 counts/rev, a 400 Hz velocity filter and one tick of encoder delay,
    at 4 kHz. Not the twin's nominal any more: see `fivebar_board_config`."""
    return _board((1.0,) * 6, (1.0,) * 6, FIVEBAR_TRUTH.torque_cap_nm)


@functools.lru_cache(maxsize=1)
def fivebar_board_config() -> BoardConfig:
    """The twin's nominal boards: the gains and caps the real arm ran (`DEPLOYED_RUN`): the as-found kp, kd (÷
    2π) × the scales fullarm_jtc sent, j2 / c1 capped at 17.984 N·m; everything else as
    `as_found_board_config`."""
    return _board(DEPLOYED_KP_SCALE, DEPLOYED_KD_SCALE, DEPLOYED_CAP_NM)


# ── the gearboxes (amendment 9, §9.4) ──────────────────────────────────────────────────────────────────────

ROBOTPARTS = "/home/bam/robotparts/parts"
_AD60 = GearRating(
    rated_nm=18.0,
    momentary_nm=80.0,
    part="stepperonline-ad60-g10-d14",
    source=f"{ROBOTPARTS}/stepperonline-ad60-g10-d14/part.py:40 (peak_torque: max permissible, 18 N·m; the "
    "datasheet states no rated torque) and :45 (momentary_permissible_torque, 80 N·m)",
)
# WHY GDZ34's column (CONTRACT 9.10 question 2): robotparts records it; which driver the arm runs is not recorded.
# WHY rated, not a repeated peak: the page publishes none, so the load ratio divides by the rated torque.
_GIM4305 = GearRating(
    rated_nm=1.05,
    momentary_nm=3.82,
    part="aifitlab-8541438771336",
    source=f"{ROBOTPARTS}/aifitlab-8541438771336/part.py:59 (rated_torque_nm, GDZ34 column, 1.05 N·m) and :61 "
    "(peak_torque_nm: stall, GDZ34 column, 3.82 N·m)",
)
FIVEBAR_GEAR_RATINGS: dict[str, GearRating] = {
    "j1": _AD60, "j2": _AD60, "c1": _AD60, "w1": _GIM4305, "w2": _GIM4305, "w3": _GIM4305,
}


# ── contact with a scene (amendment 9, §9.3) ───────────────────────────────────────────────────────────────


def _xy(values: Any, what: str) -> tuple[float, float]:
    pair = tuple(float(v) for v in values)
    if len(pair) != 2 or not all(math.isfinite(v) for v in pair):
        raise ValueError(f"{what} must be two finite numbers (m), got {values!r}")
    return pair


@dataclass(frozen=True)
class ContactItem:
    """A rigid box standing on the belt, fixed to the world: centre (x, y), size (x, y) and height (m)."""

    center_xy_m: tuple[float, float]
    size_xy_m: tuple[float, float]
    height_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "center_xy_m", _xy(self.center_xy_m, "center_xy_m"))
        object.__setattr__(self, "size_xy_m", _xy(self.size_xy_m, "size_xy_m"))
        if not (min(self.size_xy_m) > 0.0 and float(self.height_m) > 0.0):
            raise ValueError("an item has a positive size and height")
        object.__setattr__(self, "height_m", float(self.height_m))


@dataclass(frozen=True)
class ContactPost:
    """A vertical cylinder fixed to the world from the belt's top up to `top_z_m` (world, m)."""

    center_xy_m: tuple[float, float]
    radius_m: float
    top_z_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "center_xy_m", _xy(self.center_xy_m, "center_xy_m"))
        if not float(self.radius_m) > 0.0:
            raise ValueError("a post has a positive radius")
        object.__setattr__(self, "radius_m", float(self.radius_m))
        object.__setattr__(self, "top_z_m", float(self.top_z_m))


@dataclass(frozen=True)
class FivebarContact:
    """What the five-bar can touch (`Scene.extras["contact"]`): a still, horizontal belt whose top face is at
    world `belt_top_z_m`, and optionally an item on it and a post standing on it."""

    belt_top_z_m: float
    item: ContactItem | None = None
    post: ContactPost | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "belt_top_z_m", float(self.belt_top_z_m))
        if self.post is not None and not self.post.top_z_m > self.belt_top_z_m:
            raise ValueError("the post's top must be above the belt's top")


# The arm's contact geoms (amendment 9.3): primitives of the bam_fb_v2 description's collision geometry, in their
# body's frame, copied from the cad2robot bundle the bare model was reduced from (bam_fb_v2_bare.json:
# bundle 09374d7, its mjcf/scene.xml; line numbers below). The bare model keeps every body frame of that file
# (hard_stop pos -0.299658 0.0451 0 = scene.xml:2157), so a body-local primitive sits where it sat there. Only
# the large primitives of the wrist links and the claw are taken: the hundreds of sub-centimetre ones are the
# boards' parts inside the housings.
DESCRIPTION_SCENE = (
    "~/.cache/cad2robot-build/bundles/09374d7/fixtures/cad2robot/bam_fb_v2/mjcf/scene.xml"
)


@dataclass(frozen=True)
class _ArmGeom:
    name: str
    body: str
    kind: str  # "box" | "cylinder" | "sphere"
    size: tuple[float, ...]  # MuJoCo half-sizes (box), (radius, half-length) (cylinder), (radius,) (sphere)
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    source: str  # where it comes from


_WRIST_GEOMS: tuple[_ArmGeom, ...] = (
    # w1's housing (body hard_stop): motor plate, motor, bracket, side plate
    _ArmGeom("w1_plate", "hard_stop", "box", (0.031, 0.026499, 0.0062), (0.0191999, 0.0555, 5.1404e-05),
             (0.5, 0.5, -0.5, -0.5), f"{DESCRIPTION_SCENE}:2613 prim_hard_stop_114"),
    _ArmGeom("w1_motor", "hard_stop", "cylinder", (0.0265, 0.014), (-9.8e-08, 0.06, 5.1404e-05),
             (1.45e-10, -0.707107, -1.45e-10, -0.707107), f"{DESCRIPTION_SCENE}:2614 prim_hard_stop_115"),
    _ArmGeom("w1_bracket", "hard_stop", "box", (0.01975, 0.0265, 0.0225), (0.0067499, 0.0255, 5.1404e-05),
             (0.707107, -0.707107, 0.0, 0.0), f"{DESCRIPTION_SCENE}:2618 prim_hard_stop_119"),
    _ArmGeom("w1_side", "hard_stop", "box", (0.0015, 0.0265, 0.04175), (-0.0145001, 0.04475, 5.1404e-05),
             (0.707107, -0.707107, 0.0, 0.0), f"{DESCRIPTION_SCENE}:2619 prim_hard_stop_120"),
    # w2's housing (body hard_stop_2), the same parts
    _ArmGeom("w2_plate", "hard_stop_2", "box", (0.031, 0.026499, 0.0062), (-0.0555, -0.0191999, 5.1404e-05),
             (0.707107, -0.707107, 0.0, 0.0), f"{DESCRIPTION_SCENE}:3084 prim_hard_stop_2_114"),
    _ArmGeom("w2_motor", "hard_stop_2", "cylinder", (0.0265, 0.014), (-0.06, 9.8e-08, 5.1404e-05),
             (0.5, 0.5, 0.5, -0.5), f"{DESCRIPTION_SCENE}:3085 prim_hard_stop_2_115"),
    _ArmGeom("w2_bracket", "hard_stop_2", "box", (0.01975, 0.0265, 0.0225), (-0.0255, -0.0067499, 5.1404e-05),
             (0.5, 0.5, -0.5, -0.5), f"{DESCRIPTION_SCENE}:3089 prim_hard_stop_2_119"),
    _ArmGeom("w2_side", "hard_stop_2", "box", (0.0015, 0.0265, 0.04175), (-0.04475, 0.0145001, 5.1404e-05),
             (0.5, 0.5, -0.5, -0.5), f"{DESCRIPTION_SCENE}:3090 prim_hard_stop_2_120"),
    # w3's housing (body hard_stop_3)
    _ArmGeom("w3_bracket", "hard_stop_3", "box", (0.02125, 0.0265, 0.0216875), (-0.00616368, 0.0246875, 0.0),
             (0.707107, -0.707107, 0.0, 0.0), f"{DESCRIPTION_SCENE}:3448 prim_hard_stop_3_4"),
    _ArmGeom("w3_plate", "hard_stop_3", "box", (0.0264985, 0.0265, 0.00475), (-0.0216637, 0.0555, 0.0),
             (0.707107, 0.0, -0.707107, 0.0), f"{DESCRIPTION_SCENE}:3562 prim_hard_stop_3_118"),
    _ArmGeom("w3_motor", "hard_stop_3", "cylinder", (0.0265, 0.014), (-0.000913676, 0.0555, 0.0),
             (1.45e-10, -0.707107, -1.45e-10, -0.707107), f"{DESCRIPTION_SCENE}:3563 prim_hard_stop_3_119"),
)
# The claw, welded shut: its two fingers (the fixed one on hard_stop_3, the moving one on moving_finger, whose
# hinge is removed), the fixed finger's web and the moving finger's palm.
_CLAW_GEOMS: tuple[_ArmGeom, ...] = (
    _ArmGeom("claw_fixed_finger", "hard_stop_3", "box", (0.0485716, 0.0101174, 0.0116412),
             (-0.00392836, 0.115875, -0.0161723), (0.0756133, -0.703122, 0.702116, 0.0832749),
             f"{DESCRIPTION_SCENE}:3445 prim_hard_stop_3_1"),
    _ArmGeom("claw_web", "hard_stop_3", "box", (0.0045, 0.0159512, 0.0223415), (0.0105863, 0.0862181, -0.0124514),
             (0.707107, 0.707107, 0.0, 0.0), f"{DESCRIPTION_SCENE}:3446 prim_hard_stop_3_2"),
    _ArmGeom("claw_moving_finger", "moving_finger", "box", (0.0485716, 0.0101174, 0.0116412),
             (-0.0169853, 0.0603749, 0.0161723), (0.702116, -0.0832749, -0.0756133, -0.703122),
             f"{DESCRIPTION_SCENE}:3582 prim_moving_finger_0"),
    _ArmGeom("claw_palm", "moving_finger", "box", (0.0384726, 0.0185329, 0.00742922),
             (0.000960985, 0.0178153, 0.00848928), (0.377756, 0.623259, -0.373652, -0.573788),
             f"{DESCRIPTION_SCENE}:3583 prim_moving_finger_1"),
)
_FINGERS = ("claw_fixed_finger", "claw_moving_finger")
# moving_finger in hard_stop_3's frame (bam_fb_v2_bare.xml:38, no rotation); the tool site is moving_finger's origin
MOVING_FINGER_IN_WRIST = (0.0130863, 0.0555, 0.0)
# WHY 10 mm: the closed fingers are 20.2 mm thick (2 x the 0.0101174 m half-size above), so a 10 mm sphere is the
# tip's own width, not a pin; one sphere lets a flat surface meet the claw at one point (amendment 9.3).
CLAW_TIP_RADIUS_M = 0.010
CLAW_DOWN_AXIS = np.array([0.0, 1.0, 0.0])  # the tool site's +y is world -z when the claw points down (station home)


def _rotation(quat: Any) -> np.ndarray:
    """MuJoCo quaternion (w, x, y, z) -> rotation matrix."""
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _in_site_frame(geom: _ArmGeom) -> tuple[np.ndarray, np.ndarray]:
    """(centre, rotation) of a claw geom in the tool site's frame (moving_finger's: both fingers are rigid with it)."""
    pos = np.asarray(geom.pos, dtype=float)
    if geom.body == "hard_stop_3":
        pos = pos - np.asarray(MOVING_FINGER_IN_WRIST)
    elif geom.body != "moving_finger":
        raise ValueError(f"{geom.name} is not on the claw")
    return pos, _rotation(geom.quat)


def _box_corners(center: np.ndarray, rotation: np.ndarray, half: Any) -> np.ndarray:
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
    return center + (signs * np.asarray(half, dtype=float)) @ rotation.T


@functools.lru_cache(maxsize=1)
def _claw_tip() -> tuple[np.ndarray, tuple[_ArmGeom, ...]]:
    """(tip sphere centre in the site frame, the claw geoms with the fingers trimmed). The tip's lowest point is
    the fingers' lowest point when the claw points down (the most +y corners in the site frame), centred between
    them; each finger box is shortened from its free end by r / cos(tilt) so its lowest edge rises to the tip's
    centre. WHY trimmed: with the full fingers a flat surface would meet the tip and the fingers' edges at the same
    height, three contacts sharing the load instead of the one point the contract asks for."""
    corners = []
    for geom in _CLAW_GEOMS:
        if geom.name in _FINGERS:
            center, rotation = _in_site_frame(geom)
            box = _box_corners(center, rotation, geom.size)
            depth = box @ CLAW_DOWN_AXIS
            corners.append(box[depth >= depth.max() - 1e-9])
    lowest = np.vstack(corners)
    bottom = float((lowest @ CLAW_DOWN_AXIS).max())
    tip = lowest.mean(axis=0)
    tip = tip - (tip @ CLAW_DOWN_AXIS) * CLAW_DOWN_AXIS + (bottom - CLAW_TIP_RADIUS_M) * CLAW_DOWN_AXIS
    trimmed = []
    for geom in _CLAW_GEOMS:
        if geom.name not in _FINGERS:
            trimmed.append(geom)
            continue
        _, rotation_site = _in_site_frame(geom)
        long_axis_site = rotation_site[:, 0]  # the finger's length is its box x
        down = float(long_axis_site @ CLAW_DOWN_AXIS)
        cut = CLAW_TIP_RADIUS_M / abs(down)
        toward_root = -math.copysign(1.0, down) * _rotation(geom.quat)[:, 0]  # in the geom's own body frame
        pos = np.asarray(geom.pos, dtype=float) + 0.5 * cut * toward_root
        size = (geom.size[0] - 0.5 * cut, *geom.size[1:])
        trimmed.append(
            _ArmGeom(geom.name, geom.body, geom.kind, tuple(float(v) for v in size), tuple(float(v) for v in pos),
                     geom.quat, f"{geom.source}, shortened {1000 * cut:.1f} mm at its free end for the tip")
        )
    return tip, tuple(trimmed)


def arm_contact_geoms() -> tuple[_ArmGeom, ...]:
    """Every contact geom the contact plant adds to the arm: the claw tip sphere, the claw, the wrist links."""
    tip, claw = _claw_tip()
    sphere = _ArmGeom(
        "claw_tip", "moving_finger", "sphere", (CLAW_TIP_RADIUS_M,), tuple(float(v) for v in tip),
        (1.0, 0.0, 0.0, 0.0), "the claw's lowest point when it points down (both fingers' free ends), r 10 mm",
    )
    return (sphere, *claw, *_WRIST_GEOMS)


def tool_tip_below_site_m(q: Any) -> float:
    """How far the claw tip sphere's lowest point is below the tool site at drive angles `q` (m)."""
    chain = _kinematics()
    site = chain.model.site(TOOL_SITE).id
    chain.close(np.asarray(q, dtype=float))
    tip, _ = _claw_tip()
    centre = chain.data.site_xpos[site] + chain.data.site_xmat[site].reshape(3, 3) @ tip
    return float(chain.data.site_xpos[site][2] - (centre[2] - CLAW_TIP_RADIUS_M))


CONTACT_IMPEDANCE = 0.02  # solimp d, constant: arm.py ArmConfig.contact_impedance's reason (a 2 % apparent mass)
BELT_HALF_SIZE_M = (1.0, 1.0, 0.05)  # a still belt, wide enough for every pose, its top face at belt_top_z_m
_GEOM_TYPES = {"box": "mjGEOM_BOX", "cylinder": "mjGEOM_CYLINDER", "sphere": "mjGEOM_SPHERE"}


def _scene_geoms(contact: FivebarContact) -> list[tuple[str, str, tuple[float, ...], tuple[float, float, float]]]:
    """(name, kind, half-sizes, world centre) of the belt, the item and the post."""
    top = contact.belt_top_z_m
    out = [("belt", "box", BELT_HALF_SIZE_M, (0.0, 0.0, top - BELT_HALF_SIZE_M[2]))]
    if contact.item is not None:
        item = contact.item
        half = (item.size_xy_m[0] / 2.0, item.size_xy_m[1] / 2.0, item.height_m / 2.0)
        out.append(("item", "box", half, (*item.center_xy_m, top + item.height_m / 2.0)))
    if contact.post is not None:
        post = contact.post
        half_height = (post.top_z_m - top) / 2.0
        out.append(("post", "cylinder", (post.radius_m, half_height), (*post.center_xy_m, top + half_height)))
    return out


def _lowest_z(model: Any, data: Any, geom: int) -> float:
    """The lowest world z of a box, cylinder or sphere geom at the posed data."""
    import mujoco

    centre = data.geom_xpos[geom]
    rotation = data.geom_xmat[geom].reshape(3, 3)
    size = model.geom_size[geom]
    kind = int(model.geom_type[geom])
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return float((_box_corners(centre, rotation, size)[:, 2]).min())
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        axis_z = abs(float(rotation[2, 2]))
        return float(centre[2] - axis_z * size[1] - size[0] * math.sqrt(max(0.0, 1.0 - axis_z**2)))
    return float(centre[2] - size[0])


@functools.lru_cache(maxsize=32)
def _contact_model(
    payload_kg: float, truth: FivebarTruth, contact: FivebarContact, stiffness_n_m: float, damping_n_s_m: float
) -> tuple[Any, dict[str, ContactCalibration], tuple[int, ...], tuple[int, ...]]:
    """The plant model with the arm's contact geoms, the scene's geoms and one frictionless pair per arm geom x scene
    geom, each calibrated so a contact gives F = K·depth + B·depth rate (as `arm.ContactCalibration`). Returns
    (model, calibration per pair, arm geom ids, scene geom ids)."""
    import copy

    import mujoco

    spec = _model_spec(payload_kg=payload_kg, truth=truth)
    arm = arm_contact_geoms()
    for geom in arm:
        added = spec.body(geom.body).add_geom()
        added.name = geom.name
        added.type = getattr(mujoco.mjtGeom, _GEOM_TYPES[geom.kind])
        added.size = [*geom.size, *([0.0] * (3 - len(geom.size)))]
        added.pos = list(geom.pos)
        added.quat = list(geom.quat)
        added.contype = 0  # WHY 0/0: only the explicit pairs below collide; the arm never collides with itself
        added.conaffinity = 0
        added.density = 0.0  # every body has an explicit inertial: a geom adds no mass
        added.rgba = [0.85, 0.45, 0.15, 1.0] if geom.name == "claw_tip" else [0.6, 0.6, 0.65, 1.0]
    scene = _scene_geoms(contact)
    for name, kind, half, centre in scene:
        added = spec.worldbody.add_geom()
        added.name = name
        added.type = getattr(mujoco.mjtGeom, _GEOM_TYPES[kind])
        added.size = [*half, *([0.0] * (3 - len(half)))]
        added.pos = list(centre)
        added.contype = 0
        added.conaffinity = 0
        added.rgba = {"belt": [0.2, 0.2, 0.22, 1.0], "item": [0.2, 0.55, 0.3, 1.0], "post": [0.7, 0.2, 0.2, 1.0]}[name]
    d = CONTACT_IMPEDANCE
    for geom in arm:
        for name, _, _, _ in scene:
            pair = spec.add_pair()
            pair.name = f"{geom.name}|{name}"
            pair.geomname1 = geom.name
            pair.geomname2 = name
            pair.condim = 1  # frictionless: the normal spring-damper only, as amendment 1.5's belt
            pair.solref = [-1.0, -1.0]
            pair.solimp = [d, d, 0.001, 0.5, 2.0]
    model = spec.compile()
    arm_ids = tuple(int(model.geom(geom.name).id) for geom in arm)
    scene_ids = tuple(int(model.geom(name).id) for name, _, _, _ in scene)
    # the probe: per pair, its scene geom put 1 mm into its arm geom (from below, along the pair's nearest points),
    # to read MuJoCo's inverse-mass estimate of the normal row (efc_diagA; from the bodies' invweight0, so the same
    # in every configuration)
    probe = copy.deepcopy(model)
    data = mujoco.MjData(probe)
    data.qpos[:] = _Chain(probe).close(STATION_HOME_Q)
    calibration: dict[str, ContactCalibration] = {}
    for pair_id in range(model.npair):
        first, second = int(model.pair_geom1[pair_id]), int(model.pair_geom2[pair_id])
        # WHY not assume the order: the compiler may store a pair's geoms the other way round
        arm_geom, scene_geom = (first, second) if first in arm_ids else (second, first)
        probe.geom_pos[:] = model.geom_pos
        for other in scene_ids:
            probe.geom_pos[other] = (0.0, 0.0, -100.0)  # far away: one contact per probe
        mujoco.mj_kinematics(probe, data)
        # the scene geom (a box, or the upright post) right under the arm geom, its top at the geom's lowest point
        is_box = model.geom_type[scene_geom] == mujoco.mjtGeom.mjGEOM_BOX
        top_above_centre = float(probe.geom_size[scene_geom][2 if is_box else 1])
        below = _lowest_z(probe, data, arm_geom)
        centre = data.geom_xpos[arm_geom]
        probe.geom_pos[scene_geom] = (centre[0], centre[1], below - top_above_centre)
        diag = None
        for _ in range(20):  # 1 mm deeper per try, until the pair makes its contact
            probe.geom_pos[scene_geom] = probe.geom_pos[scene_geom] + np.array([0.0, 0.0, 0.001])
            mujoco.mj_forward(probe, data)
            for index in range(data.ncon):
                found = data.contact[index]
                if {int(found.geom[0]), int(found.geom[1])} == {arm_geom, scene_geom}:
                    diag = float(data.efc_diagA[found.efc_address])
                    break
            if diag is not None:
                break
        if diag is None:
            raise RuntimeError(f"contact calibration: the probe made no contact for pair {model.pair(pair_id).name}")
        solref = (-stiffness_n_m * (1.0 - d) * diag, -damping_n_s_m * (1.0 - d) * diag)
        model.pair_solref[pair_id] = solref
        calibration[model.pair(pair_id).name] = ContactCalibration(stiffness_n_m, damping_n_s_m, d, diag, solref)
    return model, calibration, arm_ids, scene_ids


# ── the plant ──────────────────────────────────────────────────────────────────────────────────────────────


class FivebarPlant(ServoPlant):
    """The `bam_fivebar` plant: the closed-chain bam_fb_v2 in MuJoCo behind one moteus board model per drive
    (the interface of `PlanarArmPlant`; no pushes). The optional articulated claw adds its CAD hinge and seventh board; `meta()` carries
    the loop's largest gap over the episode.

    Amendment 9 (§9.3): `Scene(belt=True, belt_speed_m_s=0, contact_stiffness_n_m=K, contact_damping_n_s_m=B,
    extras={"contact": FivebarContact(...)})` adds a still belt (and an item or a post) and the arm's contact geoms
    (`arm_contact_geoms`), each pair calibrated to F = K·depth + B·depth rate; every step then records the scene's
    force on the arm (`contact_force`, world), `in_contact`, a `touch` event and `contact_depth_m`. Every step, with
    or without a scene, records `gear_torque` = tau − armature · q̈ (the drive's true acceleration over the step).
    `Scene()` runs the free model exactly as before."""

    name = ARM_NAME
    joint_names: tuple[str, ...] = FIVEBAR_JOINTS
    records_gear_and_depth = True

    def __init__(
        self, *, board_config: BoardConfig | None = None, truth: FivebarTruth = FIVEBAR_TRUTH,
        articulated_claw: bool = False,
    ) -> None:
        self.truth = truth
        self.articulated_claw = articulated_claw
        self.drive_hinges = MJCF_JOINTS
        if articulated_claw:
            # WHY caller-supplied: claw boards have run in both rotor and output frames on this arm.
            if board_config is None:
                raise ValueError("the articulated claw needs its deployment's seven output-frame board settings")
            self.joint_names = FIVEBAR_JOINTS + ("claw",)
            self.drive_hinges = MJCF_JOINTS + (CLAW_JOINT,)
        super().__init__(board_config or fivebar_board_config(), truth.physics_dt_s)
        self._gravity = FivebarFeedforward("gravity")

    @property
    def home_q(self) -> tuple[float, ...]:
        return FIVEBAR_HOME_Q + ((0.0,) if self.articulated_claw else ())

    def tool_position(self, q: Any) -> np.ndarray:
        """The tool site (x, y, z) for drive angles `q`, (6,) -> (3,), (N, 6) -> (N, 3)."""
        if self.articulated_claw:
            q = np.asarray(q)
            if q.shape[-1] != len(self.joint_names):
                raise ValueError("expected seven drive angles including the claw")
            q = q[..., :-1]
        return tool_position(q)

    def reset(
        self,
        scene: Scene,
        seed: int = 0,
        *,
        timing: HostTiming | None = None,
        duration_s: float = 5.0,
    ) -> None:
        """A new episode, as `PlanarArmPlant.reset`: the arm at rest at `scene.start_q` (or home) with the
        loop closed, the boards holding it with the nominal gravity feed-forward through a 20 ms unrecorded
        pre-roll."""
        import mujoco

        refusal = (
            "the five-bar plant takes no pushes, and has no belt unless Scene.extras['contact'] = "
            "FivebarContact(belt_top_z_m, ...) says where it is"
        )
        if scene.pushes:
            raise ValueError(refusal)
        contact = scene.extras.get("contact") if scene.belt else None
        if scene.belt:
            if not isinstance(contact, FivebarContact):
                raise ValueError(refusal)
            if float(scene.belt_speed_m_s) != 0.0:
                raise ValueError("the five-bar's belt does not move (belt_speed_m_s must be 0)")
        self._mujoco = mujoco
        self.scene = scene
        self.seed = int(seed)
        self.timing = timing or HostTiming()
        self._reset_bus(seed, self.timing)
        self.contact_calibration = None
        self._arm_geoms: frozenset[int] = frozenset()
        if contact is None:
            # WHY the old model untouched: free flight must stay what it was (amendment 9.3's digest)
            model = _plant_model(float(scene.payload_kg), self.truth, self.articulated_claw)
        else:
            if self.articulated_claw:
                raise ValueError("the contact fixture uses welded finger geometry")
            model, self.contact_calibration, arm_ids, _ = _contact_model(
                float(scene.payload_kg),
                self.truth,
                contact,
                float(scene.contact_stiffness_n_m),
                float(scene.contact_damping_n_s_m),
            )
            self._arm_geoms = frozenset(arm_ids)
        self._touched = False
        start_q = np.asarray(scene.start_q if scene.start_q is not None else self.home_q, dtype=float)
        if start_q.shape != (len(self.joint_names),):
            raise ValueError(f"start_q must be {len(self.joint_names)} drive angles, got {start_q}")
        # the scene's hard stops (Scene.stops) as joint-range limits on a private copy
        # (ServoPlant._stopped_model)
        joint_ids = [model.joint(name).id for name in self.drive_hinges]
        self._model = model = self._stopped_model(model, scene, joint_ids, start_q)
        self._data = data = mujoco.MjData(model)
        self._chain = chain = _Chain(model)
        self._act = model.jnt_dofadr[joint_ids]
        self._armature = model.dof_armature[self._act].tolist()
        self.start_q = tuple(float(v) for v in start_q)
        arm_q = start_q[:len(FIVEBAR_JOINTS)]
        data.qpos[:] = chain.close(arm_q)
        data.qpos[self._act] = start_q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        self._tool_site = model.site(TOOL_SITE).id
        self._warnings_seen = self._warning_count()
        self.events: list[dict[str, Any]] = []
        self._loop_gap_max = 0.0
        preroll_ticks = int(round(PREROLL_S / self._dt))
        self._first_k = -preroll_ticks
        self._k = self._first_k
        hold = self._gravity(arm_q, np.zeros_like(arm_q), np.zeros_like(arm_q))
        if self.articulated_claw:
            hold = np.append(hold, data.qfrc_bias[self._act[-1]])
        self.boards.reset(self._first_k * self._dt, start_q, feedforward=hold)
        self._allocate(preroll_ticks + int(math.ceil(duration_s / self._dt)) + 8)
        self._last_sample_k: int | None = None
        self._seq = 0
        self._writes = 0
        self._now = self._first_k * self._dt
        self.advance(0.0)

    def advance(self, until: float) -> None:
        """Run physics and boards over every tick with k * dt < `until` (s)."""
        mujoco, model, data, boards = self._mujoco, self._model, self._data, self.boards
        dt, site, act = self._dt, self._tool_site, self._act
        qpos, qvel, qfrc, site_xpos = (
            data.qpos,
            data.qvel,
            data.qfrc_applied,
            data.site_xpos,
        )
        act_list = act.tolist()
        stops = bool(self._stops)
        arm_geoms = self._arm_geoms
        armature = self._armature
        first_k = self._first_k
        k = self._k
        gap = self._loop_gap_max
        while k * dt < until - TIME_TOLERANCE_S:
            t = k * dt
            if k - first_k >= self._capacity:
                self._grow()
            q_true = [qpos[i] for i in act_list]
            qd_true = [qvel[i] for i in act_list]
            tau = boards.step(t, q_true)
            for index, value in zip(act_list, tau, strict=True):
                qfrc[index] = value
            mujoco.mj_step(model, data)
            if stops:
                self._record_stops(k, t)
            # the equality rows come first in efc: the connect's 3 position errors at the step's state
            if data.ne:
                gap = max(gap, float(np.linalg.norm(data.efc_pos[: data.ne])))
            if k >= 0:
                # amendment 9.3: the gear's share, tau - armature * (qd after the step - qd before) / dt
                gear = self._gear_torque[k]
                for j, index in enumerate(act_list):
                    gear[j] = tau[j] - armature[j] * (qvel[index] - qd_true[j]) / dt
                if arm_geoms:
                    self._record_contact(k, t)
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
                self._tool_pos[k] = site_xpos[site]
                self._tau_ff[k] = boards.tau_ff
                self._tau_fb_board[k] = boards.tau_fb
                self._latched_tick[k] = boards.latched_tag
            k += 1
        self._k = k
        self._loop_gap_max = gap
        self._now = max(self._now, float(until))
        self._check_divergence()

    def _record_contact(self, k: int, t: float) -> None:
        """The scene's force on the arm at step k (after its mj_step: the contacts of the state at t), the
        penetration of the contact carrying the most, and the first touch. Frictionless pairs: the normal only."""
        data = self._data
        arm_geoms = self._arm_geoms
        fx = fy = fz = 0.0
        largest = 0.0
        depth = 0.0
        for index in range(data.ncon):
            contact = data.contact[index]
            force = float(data.efc_force[contact.efc_address])
            if force <= 0.0:
                continue
            frame = contact.frame
            # the normal points from geom[0] to geom[1]; the force on geom[0] is -force * normal
            sign = -1.0 if int(contact.geom[0]) in arm_geoms else 1.0
            fx += sign * force * float(frame[0])
            fy += sign * force * float(frame[1])
            fz += sign * force * float(frame[2])
            if force > largest:
                largest = force
                depth = max(-float(contact.dist), 0.0)
        self._contact_force[k] = (fx, fy, fz)
        self._contact_depth[k] = depth
        touching = largest > 0.0
        self._in_contact[k] = touching
        if touching and not self._touched:
            self._touched = True
            self.events.append({"t": t, "kind": "touch"})

    def meta(self) -> dict[str, Any]:
        """What this plant was, for EpisodeLog.meta."""
        return {
            "plant": self.name,
            "physics_dt_s": self._dt,
            "preroll_s": -self._first_k * self._dt,
            "start_q": list(self.start_q),
            "board": asdict(self.board_config),
            "truth": asdict(self.truth),
            "model": MODEL_PATH.name,
            "tool_site": TOOL_SITE,
            "payload_kg": float(self.scene.payload_kg),
            "loop_gap_max_m": float(self._loop_gap_max),
            "gear_ratings": {joint: asdict(rating) for joint, rating in FIVEBAR_GEAR_RATINGS.items()},
            "contact_calibration": None
            if self.contact_calibration is None
            else {name: asdict(value) for name, value in self.contact_calibration.items()},
        }


# ── the targets ────────────────────────────────────────────────────────────────────────────────────────────

# WHY dev000 at 0.5 as the base (nominal) path: the speed the real showcase ran dev000 at (arm_motion_bench
# scripts/bam_fb_real_showcase.py: the rung with the lowest moving RMS and stop error that ends at READY F),
# so a real log of the same tape compares one to one with path@nominal; slow and fast are lane A's x2.0 / x0.9
# time scales of it.
PATH_TAPE = "bam_fb/workspace-dev-000__s0.5.npz"


@functools.lru_cache(maxsize=1)
def fivebar_targets() -> tuple[Any, ...]:
    """The five-bar's fixed targets (§5.4): dev000 at 0.5 time-scaled to slow / nominal / fast, lane A's sweep
    around home, the collision; path runs start at the tape's start (the station home). R2's gates, 100 Hz
    host."""
    from robot_controllers.bench.arm_tapes import TapeScript, tape_targets
    from robot_controllers.bench.rungs import rung

    base = rung("R2.FastFreeSpace")
    return tape_targets(
        ARM_NAME,
        TapeScript(PATH_TAPE, ARM_NAME),
        gates=base.gates,
        timing=HostTiming(),
        path_text="arm_motion_bench's BAM FB workspace v2 dev000 tape at 0.5 "
        "(ISO 9283 line + rectangle, bam_ruckig)",
    )


# ── the registry ───────────────────────────────────────────────────────────────────────────────────────────


def _plant(board_config: BoardConfig | None = None) -> FivebarPlant:
    return FivebarPlant(board_config=board_config)


def _feedforward(name: str, model_error: ModelError | None = None) -> FivebarFeedforward:
    return FivebarFeedforward(name, model_error)


SPEC = register(
    ArmSpec(
        name=ARM_NAME,
        title="BAM five-bar (6 drives)",
        joint_names=FIVEBAR_JOINTS,
        home_q=FIVEBAR_HOME_Q,
        plant=_plant,
        board_config=fivebar_board_config,
        feedforward=_feedforward,
        mass_matrix=fivebar_mass_matrix,
        tool_position=tool_position,
        targets=fivebar_targets,
        real_station="bam_fb",
    )
)
