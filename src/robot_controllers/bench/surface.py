"""Surface-following bench: the UR5e with a Robotiq 2F-85 (closed, rigid) above a table, a belt, a raised column
or a slope, in MuJoCo, driven by the surface-following controller through the same moteus board model and bus
as every other plant here (`Ur5ePlant` with a mounted scene). CONTRACT amendment 6.

    from robot_controllers.bench.surface import SCENES, run_surface, surface_metrics
    log = run_surface(SCENES["table_slide"])
    surface_metrics(log)

- **Arm.** `Ur5ePlant`'s vendored UR5e (its truth: armature, Coulomb, viscous, 150/28 N·m caps) and its boards,
  through `model_factory`, so the dynamics are the bench's own. With `visuals=True` the Menagerie UR5e and 2F-85
  meshes are added as massless, non-colliding geoms (only for video; the dynamics do not change, a test pins it).
- **Gripper.** The 2F-85 closed: its four pad boxes at the closed pose (from the Menagerie model's own linkage,
  `GRIPPER_*` constants; a test re-derives them when the Menagerie is present), one rigid body of 1.05 kg (the
  Menagerie model's mass). The tool point is the fingertip (`fingertip` site), 173.4 mm out from the flange.
- **Force sensing.** A wrist F/T between flange and gripper (MuJoCo force + torque sensors at the `ft` site), as a
  UR5e e-Series has built in; reported as the external wrench on the tool in the tool frame, raw (gripper weight
  included), with white noise σ = `FT_NOISE_N` (UR5e datasheet: force precision 3.5 N, read as ~3.5 σ).
- **Bus.** UR RTDE: 500 Hz host, 1 ms each way.
- **Truth for the metrics** is MuJoCo's own: contact normal force between the pads and the surfaces, and the
  fingertip's true position. The controller never sees either.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.trajectory import PoseTrajectory

from robot_controllers.bench.types import HostTiming, Scene
from robot_controllers.bench.ur5e import (
    MODEL_PATH,
    UR5E_JOINTS,
    UR5E_TRUTH,
    Ur5ePlant,
    Ur5eTruth,
    ur5e_board_config,
)
from robot_controllers.controllers.surface_following import (
    PHASES,
    StepDetectorConfig,
    SurfaceFollowingConfig,
    SurfaceFollowingController,
)

MENAGERIE = Path.home() / ".cache" / "mujoco_menagerie"
FT_NOISE_N = 1.0
FT_TORQUE_NOISE_NM = 0.02
# WHY 2^20 counts and not the bench's moteus 2^14: at 2^14 one count is 0.38 mrad, ~0.2 mm at the tool, and the
# stiff joint PD dithered between counts against the surface (40-50 N spikes on a 10 N press, measured 2026-12-01).
# A UR5e's absolute joint encoders are far finer (0.03 mm pose repeatability); 2^20 is our assumption, not a datasheet.
UR_ENCODER_COUNTS = 2**20
RTDE_TIMING = HostTiming(rate_hz=500.0, command_delay_s=0.001, reply_delay_s=0.001, include_compute=False)

# The closed 2F-85 in the gripper frame (z = approach, origin = the flange's attachment site). Derived from the
# Menagerie 2f85.xml driven fully closed (ctrl 255, gravity off, 1 s): pad boxes at x ±4.2-4.7 mm, z 129.0-166.4 mm
# above base_mount, which sits 7 mm out from the flange. Axis-aligned here (the real pads tilt 1.4°).
GRIPPER_MASS_KG = 1.0526
GRIPPER_MOUNT_M = 0.007
GRIPPER_PAD_CENTRE_X_M = 0.0044
GRIPPER_PAD_HALF_M = (0.004, 0.011, 0.0187)
GRIPPER_PAD_CENTRE_Z_M = GRIPPER_MOUNT_M + 0.1477
FINGERTIP_M = GRIPPER_PAD_CENTRE_Z_M + GRIPPER_PAD_HALF_M[2]  # 0.1734
TIP_RADIUS_M = 0.006  # the rounded silicone tip across both closed pads
TIP_HALF_LENGTH_X_M = 0.0  # a round tip leaves an edge when its centre passes it
# tool pointing straight down, finger-separation axis along world x
DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
SURFACE_SOLREF = (0.04, 1.0)  # a belt cover of 25-70 kN/m at 10 N with this arm (tests/test_surface_bench.py measures it)
# WHY the plant's own Coulomb law and frictionless MuJoCo contacts (as CONTRACT amendment 1.5 did for the planar
# belt): MuJoCo's soft friction on a stiffly held, sliding tool chattered it off the surface (contact 55-87 % of a
# 10 N slide at mu 0.2-0.4, 0 Hz-130 Hz, measured 2026-12-01); with mu 0 it held 100 %.
SURFACE_FRICTION = 0.4
FRICTION_SLIP_M_S = 0.02  # below this slip speed the Coulomb law is smoothed (tanh)


@dataclass(frozen=True)
class Block:
    """A static box: centre (m), half sizes (m), tilt about world y (deg), colour, and whether it is a surface."""

    name: str
    centre: tuple[float, float, float]
    half: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.25, 0.27, 0.3, 1.0)
    tilt_deg: float = 0.0
    surface: bool = True


@dataclass(frozen=True)
class SurfaceScene:
    """One surface-following task: the blocks, the slide (start, end, speed), the set force and the truth."""

    name: str
    title: str
    blocks: tuple[Block, ...]
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    surface_z_at_start: float  # the true top under the start (m)
    speed_m_s: float = 0.05
    approach_height_m: float = 0.02  # the fingertip starts this far above the surface
    force_n: float = 10.0
    true_edge_x: float | None = None  # where the surface ends along x (m), for the step tests
    expect_step: bool = False
    hold_after_s: float = 0.6
    camera: tuple[float, float, float, float, float, float] = (0.47, 0.0, 0.17, 0.85, 105.0, -14.0)

    def surface_z(self, x: float) -> float | None:
        """The true top surface z at (x, start y), or None off every surface."""
        best = None
        y = self.start_xy[1]
        for block in self.blocks:
            if not block.surface:
                continue
            cx, cy, cz = block.centre
            hx, hy, hz = block.half
            tilt = math.radians(block.tilt_deg)
            # the top face of a box tilted about y: z = cz + hz / cos(t) - (x - cx) tan(t)
            if abs(y - cy) > hy:
                continue
            if abs((x - cx) * math.cos(tilt)) > hx * 1.0000001:
                continue
            z = cz + hz / math.cos(tilt) - (x - cx) * math.tan(tilt)
            best = z if best is None else max(best, z)
        return best


def _belt_blocks(x0: float, x1: float, top: float, width: float = 0.5) -> tuple[Block, ...]:
    """A conveyor belt as boxes: the belt (dark rubber) on a frame, two end rollers and legs (visual only)."""
    cx, half_x = (x0 + x1) / 2, (x1 - x0) / 2
    deck = (
        Block("belt", (cx, 0.0, top - 0.004), (half_x, width / 2, 0.004), (0.12, 0.12, 0.13, 1.0)),
        Block("frame", (cx, 0.0, top - 0.035), (half_x, width / 2 + 0.03, 0.027), (0.62, 0.64, 0.68, 1.0),
              surface=False),
    )
    if top - 0.062 <= 0.0:  # a low deck stands on the floor: no legs
        return deck
    return deck + (
        Block("leg_a", (x0 + 0.04, width / 2, (top - 0.062) / 2), (0.02, 0.02, (top - 0.062) / 2),
              (0.5, 0.5, 0.55, 1.0), surface=False),
        Block("leg_b", (x1 - 0.04, width / 2, (top - 0.062) / 2), (0.02, 0.02, (top - 0.062) / 2),
              (0.5, 0.5, 0.55, 1.0), surface=False),
    )


SCENES: dict[str, SurfaceScene] = {
    scene.name: scene
    for scene in (
        SurfaceScene(
            "table_slide", "Table slide: land on the belt and slide 25 cm at 10 N",
            _belt_blocks(0.15, 0.80, 0.10), start_xy=(0.33, 0.0), end_xy=(0.58, 0.0), surface_z_at_start=0.10,
        ),
        SurfaceScene(
            "table_edge", "Table edge: slide off the end of the table",
            _belt_blocks(0.10, 0.50, 0.10), start_xy=(0.40, 0.0), end_xy=(0.62, 0.0), surface_z_at_start=0.10,
            true_edge_x=0.50, expect_step=True,
        ),
        SurfaceScene(
            "column_edge", "Column edge: land on a raised column and slide off its edge",
            _belt_blocks(0.15, 0.80, 0.05)
            + (Block("column", (0.45, 0.0, 0.05 + 0.04), (0.04, 0.04, 0.04), (0.85, 0.45, 0.15, 1.0)),),
            start_xy=(0.45, 0.0), end_xy=(0.60, 0.0), surface_z_at_start=0.13, true_edge_x=0.49, expect_step=True,
        ),
        SurfaceScene(
            "slope", "Gentle slope (no step): a 4° ramp the tool must follow without naming a step",
            (Block("ramp", (0.47, 0.0, 0.08), (0.30, 0.25, 0.02), (0.2, 0.35, 0.45, 1.0), tilt_deg=4.0),),
            start_xy=(0.33, 0.0), end_xy=(0.60, 0.0), surface_z_at_start=0.08 + 0.02 / math.cos(math.radians(4.0))
            - (0.33 - 0.47) * math.tan(math.radians(4.0)),
        ),
    )
}


# ── the model ──────────────────────────────────────────────────────────────────────────────────────────────────


def _rgba_of(model: Any, geom: int) -> list[float]:
    mat = int(model.geom_matid[geom])
    return list(model.mat_rgba[mat]) if mat >= 0 else list(model.geom_rgba[geom])


def _mat_to_quat(matrix: np.ndarray) -> np.ndarray:
    import mujoco

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix, float).reshape(9))
    return quat


def _authored_frame(model: Any, geom: int, position: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The geom frame as authored, from its compiled frame: MuJoCo re-centres a mesh on its own centroid and moves the
    compiled geom frame there (mesh_pos / mesh_quat), and re-adding the mesh file would apply that shift twice."""
    import mujoco

    mesh = int(model.geom_dataid[geom])
    offset_rotation = np.zeros(9)
    mujoco.mju_quat2Mat(offset_rotation, model.mesh_quat[mesh])
    authored = rotation @ offset_rotation.reshape(3, 3).T
    return position - authored @ model.mesh_pos[mesh], authored


def _add_arm_visuals(spec: Any) -> None:
    """The Menagerie UR5e's visual meshes on the vendored bodies (massless, non-colliding)."""
    import mujoco

    folder = MENAGERIE / "universal_robots_ur5e"
    menagerie = mujoco.MjModel.from_xml_path(str(folder / "ur5e.xml"))
    added: set[str] = set()
    for geom in range(menagerie.ngeom):
        if menagerie.geom_group[geom] != 2 or menagerie.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body_name = menagerie.body(int(menagerie.geom_bodyid[geom])).name
        mesh_name = menagerie.mesh(int(menagerie.geom_dataid[geom])).name
        if mesh_name not in added:
            spec.add_mesh(name=f"ur_{mesh_name}", file=str(folder / "assets" / f"{mesh_name}.obj"))
            added.add(mesh_name)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, menagerie.geom_quat[geom])
        position, authored = _authored_frame(menagerie, geom, menagerie.geom_pos[geom], rotation.reshape(3, 3))
        spec.body(body_name).add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"ur_{mesh_name}", pos=position,
            quat=_mat_to_quat(authored), rgba=_rgba_of(menagerie, geom), contype=0, conaffinity=0, group=2,
            mass=0.0, density=0.0,
        )


def closed_gripper_poses() -> list[tuple[str, np.ndarray, np.ndarray, list[float]]]:
    """(mesh file, pos, quat, rgba) of every visual geom of the Menagerie 2F-85 driven fully closed, in the
    base_mount frame; and, as a check of the constants above, its pad boxes (`pad:` entries with their sizes)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "robotiq_2f85" / "2f85.xml"))
    model.opt.gravity[:] = 0.0
    data = mujoco.MjData(model)
    data.ctrl[0] = 255.0
    for _ in range(4000):
        mujoco.mj_step(model, data)
    base = model.body("base_mount").id
    rotation_base = data.xmat[base].reshape(3, 3)
    origin = data.xpos[base]
    out = []
    for geom in range(model.ngeom):
        rotation = rotation_base.T @ data.geom_xmat[geom].reshape(3, 3)
        position = rotation_base.T @ (data.geom_xpos[geom] - origin)
        if model.geom_group[geom] == 2 and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.mesh(int(model.geom_dataid[geom])).name
            position, rotation = _authored_frame(model, geom, position, rotation)
            out.append((f"{mesh}.stl", position, _mat_to_quat(rotation), _rgba_of(model, geom)))
        elif model.geom(geom).name.endswith(("pad1", "pad2")):
            out.append((f"pad:{model.geom(geom).name}", position, _mat_to_quat(rotation), list(model.geom_size[geom])))
    return out


def _add_gripper(spec: Any, visuals: bool) -> None:
    import mujoco

    wrist = spec.body("wrist_3_link")
    # WHY at the vendored tool site's pose: that is the flange (Menagerie's attachment_site)
    gripper = wrist.add_body(name="gripper", pos=[0.0, 0.1, 0.0], quat=[-1.0, 1.0, 0.0, 0.0])
    gripper.mass = GRIPPER_MASS_KG
    gripper.ipos = [0.0, 0.0, 0.06]
    gripper.inertia = [0.0040, 0.0040, 0.0012]
    gripper.explicitinertial = True
    gripper.add_site(name="ft", pos=[0.0, 0.0, 0.0], size=[0.004] * 3)
    gripper.add_site(name="fingertip", pos=[0.0, 0.0, FINGERTIP_M], size=[0.003] * 3, rgba=[1.0, 0.2, 0.2, 1.0])
    # WHY one rounded tip and not the two flat pad boxes: box-on-box contact between a stiffly held tool and a
    # flat surface rocks between its corner points and chattered at 200+ Hz in the board loop (measured
    # 2026-12-01); the closed pads' silicone ends are rounded, so a capsule across them (along y, the pads' long
    # side) with its lowest point at the pad bottom is both truer and one contact line.
    gripper.add_geom(
        name="tip", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[TIP_RADIUS_M, GRIPPER_PAD_HALF_M[1] - TIP_RADIUS_M, 0.0],
        pos=[0.0, 0.0, FINGERTIP_M - TIP_RADIUS_M], quat=[0.7071067811865476, 0.7071067811865476, 0.0, 0.0],
        rgba=[0.2, 0.2, 0.2, 1.0], condim=1, contype=1, conaffinity=1, mass=0.0,
        density=0.0, solref=list(SURFACE_SOLREF), group=3 if visuals else 0,
    )
    for side, sign in (("left", -1.0), ("right", 1.0)):  # the pad blocks above the tip, for the picture only
        gripper.add_geom(
            name=f"{side}_pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(GRIPPER_PAD_HALF_M),
            pos=[sign * GRIPPER_PAD_CENTRE_X_M, 0.0, GRIPPER_PAD_CENTRE_Z_M], rgba=[0.2, 0.2, 0.2, 1.0],
            contype=0, conaffinity=0, mass=0.0, density=0.0, group=3 if visuals else 0,
        )
    spec.add_sensor(name="ft_force", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname="ft")
    spec.add_sensor(name="ft_torque", type=mujoco.mjtSensor.mjSENS_TORQUE, objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname="ft")
    if not visuals:
        return
    folder = MENAGERIE / "robotiq_2f85" / "assets"
    for index, (mesh, position, quat, rgba) in enumerate(closed_gripper_poses()):
        if mesh.startswith("pad:"):
            continue
        name = f"g_{index}"
        spec.add_mesh(name=name, file=str(folder / mesh), scale=[0.001] * 3)
        gripper.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                         pos=np.asarray(position) + [0.0, 0.0, GRIPPER_MOUNT_M], quat=quat, rgba=rgba,
                         contype=0, conaffinity=0, group=2, mass=0.0, density=0.0)


def _add_world(spec: Any, scene: SurfaceScene, visuals: bool) -> None:
    import mujoco

    world = spec.worldbody
    world.add_light(pos=[0.4, -0.6, 2.0], dir=[0.0, 0.3, -1.0], diffuse=[0.75, 0.75, 0.75])
    world.add_light(pos=[-0.5, 0.8, 1.6], dir=[0.3, -0.4, -1.0], diffuse=[0.35, 0.35, 0.35])
    if visuals:
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.86, 0.87, 0.88], rgb2=[0.80, 0.81, 0.83], width=512, height=512)
        spec.add_material(name="floor", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.05)
        world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2.0, 2.0, 0.05], pos=[0.0, 0.0, -0.001],
                       material="floor", contype=0, conaffinity=0)
        spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
    for block in scene.blocks:
        tilt = math.radians(block.tilt_deg)
        quat = [math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0]
        world.add_geom(
            name=block.name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(block.half), pos=list(block.centre),
            quat=quat, rgba=list(block.rgba), contype=1 if block.surface else 0, conaffinity=1 if block.surface else 0,
            solref=list(SURFACE_SOLREF), condim=1,
        )


def scene_model(scene: SurfaceScene, *, visuals: bool = False, truth: Ur5eTruth = UR5E_TRUTH) -> Any:
    """The compiled MjModel: the vendored UR5e + the closed 2F-85 + the scene's blocks, with the truth's joints."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    if visuals and (MENAGERIE / "universal_robots_ur5e" / "ur5e.xml").exists():
        _add_arm_visuals(spec)
        gripper_visuals = (MENAGERIE / "robotiq_2f85" / "2f85.xml").exists()
    else:
        gripper_visuals = False
    _add_gripper(spec, gripper_visuals)
    _add_world(spec, scene, visuals)
    model = spec.compile()
    model.dof_armature[:] = truth.armature_kg_m2
    model.dof_damping[:] = truth.damping_nm_s_rad
    model.dof_frictionloss[:] = truth.frictionloss_nm
    return model


# ── the arm's models, as the controller is given them (pure functions on private copies) ────────────────────────


class SceneKinematics:
    """`q -> (fingertip position, rotation, 6×6 jacobian)` on a private MjData of the scene's model."""

    def __init__(self, model: Any) -> None:
        import mujoco

        self._mujoco = mujoco
        self._model = model
        self._data = mujoco.MjData(model)
        self._site = model.site("fingertip").id
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def __call__(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mujoco, model, data = self._mujoco, self._model, self._data
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, self._jacp, self._jacr, self._site)
        return (data.site_xpos[self._site].copy(), data.site_xmat[self._site].reshape(3, 3).copy(),
                np.vstack([self._jacp, self._jacr]))


class SceneGravity:
    """`ff(q, qd, qdd) -> gravity torque` of the mounted arm (gripper included), on a private MjData."""

    def __init__(self, model: Any) -> None:
        import mujoco

        self._mujoco = mujoco
        self._model = model
        self._data = mujoco.MjData(model)
        self._out = np.zeros(model.nv)

    def __call__(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        mujoco, model, data = self._mujoco, self._model, self._data
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_rne(model, data, 0, self._out)
        return self._out.copy()


def solve_ik(model: Any, position: np.ndarray, rotation: np.ndarray = DOWN,
             seed_q: tuple[float, ...] = (math.pi, -1.3, 1.8, -2.07, -1.5708, 0.0), iterations: int = 300) -> np.ndarray:
    """Joint angles that put the fingertip at `position` with `rotation` (damped least squares from `seed_q`)."""
    from robot_controllers.controllers.surface_following import _rotvec

    kinematics = SceneKinematics(model)
    q = np.array(seed_q, dtype=float)
    for _ in range(iterations):
        p, r, j = kinematics(q)
        error = np.concatenate([position - p, _rotvec(rotation @ r.T)])
        if np.linalg.norm(error) < 1e-9:
            break
        q = q + j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), error)
    # WHY wrap: the joints are limited to +-2 pi, and the base faces -x at pan 0 (the scene is at +x)
    return (q + math.pi) % (2.0 * math.pi) - math.pi


# ── the plant ──────────────────────────────────────────────────────────────────────────────────────────────────


class SurfacePlant(Ur5ePlant):
    """`Ur5ePlant` on a surface scene, plus the wrist F/T and MuJoCo's contact truth."""

    name = "ur5e_surface"

    def __init__(self, scene: SurfaceScene, *, visuals: bool = False, seed: int = 0) -> None:
        self.surface_scene = scene
        self._visuals = visuals
        self._model_cache: Any = None
        super().__init__(model_factory=self._factory,
                         board_config=replace(ur5e_board_config(), encoder_counts_per_rev=UR_ENCODER_COUNTS))
        self._rng = np.random.default_rng([seed, 6])

    def _factory(self, payload_kg: float, truth: Ur5eTruth) -> Any:
        if self._model_cache is None:
            self._model_cache = scene_model(self.surface_scene, visuals=self._visuals, truth=truth)
        return self._model_cache

    @property
    def model(self) -> Any:
        return self._model

    @property
    def data(self) -> Any:
        return self._data

    def read_wrench(self) -> np.ndarray:
        """The external wrench on the tool (force, torque) in the tool frame as the F/T reads it: gripper weight
        included, with noise. WHY the minus: MuJoCo's force sensor gives what the gripper's parent (the flange)
        exerts on it, so the environment's push is the negative of the change."""
        model, data = self._model, self._data
        force = -data.sensor("ft_force").data.copy()
        torque = -data.sensor("ft_torque").data.copy()
        # the sensor frame (ft site) and the fingertip share the gripper body's axes, so this is the tool frame
        force += FT_NOISE_N * self._rng.standard_normal(3)
        torque += FT_TORQUE_NOISE_NM * self._rng.standard_normal(3)
        _ = model
        return np.concatenate([force, torque])

    def contact_truth(self) -> float:
        """MuJoCo's total normal contact force between the gripper pads and the scene (N)."""
        import mujoco

        model, data = self._model, self._data
        total = 0.0
        frame = np.zeros(6)
        pads = {model.geom("tip").id}
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.geom1 in pads or contact.geom2 in pads:
                mujoco.mj_contactForce(model, data, index, frame)
                total += float(frame[0])
        return total

    def fingertip(self) -> np.ndarray:
        return self._data.site("fingertip").xpos.copy()

    def apply_friction(self, normal_force: float) -> np.ndarray:
        """Coulomb friction mu·N against the tip's tangential slip (tanh-smoothed below FRICTION_SLIP_M_S), held on
        the gripper body as xfrc_applied until the next host tick; returns the friction force (world, N)."""
        import mujoco

        model, data = self._model, self._data
        site = model.site("fingertip").id
        body = model.body("gripper").id
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
        slip = velocity[3:].copy()
        slip[2] = 0.0  # the surfaces here are level or gently tilted: the tangential slip is the horizontal part
        speed = float(np.linalg.norm(slip))
        force = np.zeros(3)
        if normal_force > 0.0 and speed > 1e-9:
            force = -SURFACE_FRICTION * normal_force * math.tanh(speed / FRICTION_SLIP_M_S) * slip / speed
        lever = data.site_xpos[site] - data.xipos[body]
        data.xfrc_applied[body, :3] = force
        data.xfrc_applied[body, 3:] = np.cross(lever, force)
        return force


# ── the episode ────────────────────────────────────────────────────────────────────────────────────────────────


def slide_path(scene: SurfaceScene, rotation: np.ndarray = DOWN, sample_s: float = 0.02) -> PoseTrajectory:
    """The input message: a straight slide from start to end at the scene's speed, the tool held level. Its z is
    the approach start height (the normal axis is force-controlled once in contact)."""
    start = np.array([*scene.start_xy, scene.surface_z_at_start + scene.approach_height_m])
    end = np.array([*scene.end_xy, start[2]])
    duration = float(np.linalg.norm(end - start)) / scene.speed_m_s
    steps = max(2, int(math.ceil(duration / sample_s)) + 1)
    t = np.linspace(0.0, duration, steps)
    w = t / duration
    # WHY minimum-jerk timing: the tangential start and stop are smooth, so the force loop is not kicked
    blend = 10 * w**3 - 15 * w**4 + 6 * w**5
    positions = start + blend[:, None] * (end - start)
    quat_wxyz = _mat_to_quat(rotation)
    quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
    return PoseTrajectory(t=t, positions=positions, orientations=np.tile(quat_xyzw, (steps, 1)))


def default_config(scene: SurfaceScene, model: Any, **overrides: Any) -> SurfaceFollowingConfig:
    detector = StepDetectorConfig(force_n=scene.force_n, tip_extent_m=TIP_HALF_LENGTH_X_M)
    base = SurfaceFollowingConfig(
        kinematics=SceneKinematics(model), feedforward=SceneGravity(model), force_n=scene.force_n,
        detector=detector,
    )
    return replace(base, **overrides) if overrides else base


@dataclass
class SurfaceLog:
    scene: SurfaceScene
    t: np.ndarray
    rows: dict[str, np.ndarray]
    events: list[Any]
    status: str
    message: str
    config: SurfaceFollowingConfig
    frames: list[np.ndarray] = field(default_factory=list)
    frame_t: list[float] = field(default_factory=list)


def run_surface(scene: SurfaceScene, *, seed: int = 0, visuals: bool = False, render: tuple[int, int] | None = None,
                fps: float = 30.0, config_overrides: dict[str, Any] | None = None,
                duration_s: float | None = None, on_frame: Any = None) -> SurfaceLog:
    """Run the surface-following controller on `scene` through the UR5e board loop at the RTDE rate.

    `render=(width, height)` records frames at `fps` of the real simulation (offscreen, MUJOCO_GL=egl), kept in the
    log, or handed to `on_frame(image, t)` instead (a long video does not have to fit in memory)."""
    import mujoco

    plant = SurfacePlant(scene, visuals=visuals, seed=seed)
    model = plant._factory(0.0, UR5E_TRUTH)
    path = slide_path(scene)
    start_q = solve_ik(model, path.positions[0])
    config = default_config(scene, model, **(config_overrides or {}))
    approach_s = scene.approach_height_m / config.approach_speed_m_s + 0.3
    if duration_s is None:
        duration_s = config.tare_s + approach_s + float(path.t[-1]) + scene.hold_after_s + 0.8
    timing = RTDE_TIMING
    plant.reset(Scene(start_q=tuple(float(v) for v in start_q)), seed, timing=timing, duration_s=duration_s)
    controller = SurfaceFollowingController(path, config, joint_names=UR5E_JOINTS)
    renderer = camera = None
    if render is not None:
        renderer = mujoco.Renderer(plant.model, render[1], render[0])
        camera = mujoco.MjvCamera()
        cx, cy, cz, distance, azimuth, elevation = scene.camera
        camera.lookat[:] = (cx, cy, cz)
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    period = timing.period_s
    names = ("t", "force_n", "force_raw_n", "height_m", "height_cmd_m", "s_m", "surface_fit_m", "residual_m", "slope",
             "phase", "contact_truth_n", "tip_x", "tip_y", "tip_z", "true_surface_z")
    rows: dict[str, list[float]] = {name: [] for name in names}
    frames: list[np.ndarray] = []
    frame_t: list[float] = []
    next_frame = 0.0
    previous = None
    try:
        for k in range(int(duration_s / period)):
            wake = k * period
            plant.advance(wake)
            truth_n = plant.contact_truth()
            plant.apply_friction(truth_n)
            state = plant.read()
            controller.observe_wrench(plant.read_wrench())
            dt = 0.0 if previous is None else wake - previous
            previous = wake
            command, _ = controller.tick(state.joint_state(), dt)
            command = command.replace(header=command.header.replace(stamp=wake), state_stamp=state.header.stamp,
                                      state_seq=state.seq)
            plant.write(command)
            diag = controller.diagnostics()
            tip = plant.fingertip()
            true_z = scene.surface_z(float(tip[0]))
            values = {"t": wake, "contact_truth_n": truth_n, "tip_x": tip[0], "tip_y": tip[1],
                      "tip_z": tip[2], "true_surface_z": math.nan if true_z is None else true_z}
            for name in names:
                rows[name].append(float(values[name]) if name in values else float(diag.get(name, math.nan)))
            if renderer is not None and wake + 1e-9 >= next_frame:
                renderer.update_scene(plant.data, camera)
                if on_frame is not None:
                    on_frame(renderer.render(), wake)
                else:
                    frames.append(renderer.render().copy())
                    frame_t.append(wake)
                next_frame += 1.0 / fps
    finally:
        if renderer is not None:
            renderer.close()
    arrays = {name: np.asarray(values) for name, values in rows.items()}
    return SurfaceLog(scene, arrays["t"], arrays, list(controller.events), controller.status, controller.message,
                      config, frames, frame_t)


# ── the metrics and the rungs (the ruler for this box; frozen with tests/test_surface_acceptance.py) ────────────


def surface_metrics(log: SurfaceLog) -> dict[str, float | int | None]:
    """What the rungs gate on. The slide window is from 0.3 s after first contact to the path end or the step."""
    r = log.rows
    t = log.t
    phase = r["phase"]
    follow = phase == PHASES.index("follow")
    contact_events = [e for e in log.events if e.name == "surface_contact"]
    steps = [e for e in log.events if e.name == "surface_step"]
    out: dict[str, float | int | None] = {
        "contacted": int(bool(contact_events)),
        "steps_named": len(steps),
        "force_peak_n": float(np.max(r["contact_truth_n"])) if len(t) else None,
        "aborted": int(log.status == "aborted"),
    }
    if contact_events:
        t0 = contact_events[0].time_s + 0.3
        t1 = steps[0].payload["last_contact_t_s"] if steps else (t[follow][-1] if follow.any() else t0)
        window = (t >= t0) & (t <= t1) & follow
        truth = r["contact_truth_n"][window]
        out["slide_s"] = float(t1 - t0)
        out["contact_fraction_pct"] = float(100.0 * np.mean(truth > 0.5)) if truth.size else None
        out["force_rms_error_n"] = float(np.sqrt(np.mean((truth - log.scene.force_n) ** 2))) if truth.size else None
        out["force_mean_n"] = float(np.mean(truth)) if truth.size else None
        out["slide_distance_mm"] = float(1e3 * (np.ptp(r["tip_x"][window]))) if truth.size else None
    if steps:
        p = steps[0].payload
        edge_x = float(p["edge_xyz_m"][0])
        out["edge_x_mm"] = 1e3 * edge_x
        if log.scene.true_edge_x is not None:
            out["edge_error_mm"] = 1e3 * abs(edge_x - log.scene.true_edge_x)
        after = t >= p["last_contact_t_s"]
        surface = p["surface_height_m"]
        # how far the fingertip went below the surface it was on, after it left it (the bounded drop)
        out["drop_below_surface_mm"] = float(1e3 * max(0.0, surface - np.min(r["tip_z"][after])))
        out["step_kind"] = p["kind"]
        out["detect_delay_s"] = float(steps[0].time_s - p["last_contact_t_s"])
    return out


@dataclass(frozen=True)
class SurfaceRung:
    """One surface-following rung: a scene and its gates (CONTRACT amendment 6). Frozen 2026-12-01 before tuning;
    a controller that fails one is a finding, never a reason to move the number."""

    id: str
    scene: str
    gates: tuple[Any, ...]

    @property
    def title(self) -> str:
        return SCENES[self.scene].title


def _surface_rungs() -> tuple[SurfaceRung, ...]:
    from robot_controllers.bench.types import Gate

    keeps_contact = (
        Gate("contact_fraction_pct", ">=", 99.0, "the tool left the surface while it should have been sliding on it"),
        Gate("force_peak_n", "<=", 25.0, "an impact or a press well above the 10 N set force"),
        Gate("aborted", "==", 0, "the force limit tripped"),
    )
    return (
        SurfaceRung("SF1.TableSlide", "table_slide", keeps_contact + (
            Gate("force_rms_error_n", "<=", 3.0, "the normal force wandered off its 10 N set point"),
            Gate("slide_distance_mm", ">=", 240.0, "it did not slide the 250 mm path"),
            Gate("steps_named", "==", 0, "it named a step on a flat belt"),
        )),
        SurfaceRung("SF2.TableEdge", "table_edge", keeps_contact + (
            Gate("steps_named", "==", 1, "it slid off the table without naming the step"),
            Gate("edge_error_mm", "<=", 5.0, "the named edge is not where the table ends"),
            Gate("drop_below_surface_mm", "<=", 8.0, "it chased the surface down past the bounded drop"),
        )),
        SurfaceRung("SF3.ColumnEdge", "column_edge", keeps_contact + (
            Gate("steps_named", "==", 1, "it slid off the column without naming the step"),
            Gate("edge_error_mm", "<=", 5.0, "the named edge is not where the column ends"),
            Gate("drop_below_surface_mm", "<=", 8.0, "it chased the surface down past the bounded drop"),
        )),
        SurfaceRung("SF4.GentleSlope", "slope", keeps_contact + (
            Gate("force_rms_error_n", "<=", 3.0, "the normal force wandered off its set point on the ramp"),
            Gate("slide_distance_mm", ">=", 240.0, "it did not slide the ramp"),
            Gate("steps_named", "==", 0, "a smooth 4° ramp was named a step (false positive)"),
        )),
    )


SURFACE_RUNGS: tuple[SurfaceRung, ...] = _surface_rungs()


def judge_rung(rung: SurfaceRung, metrics: dict[str, Any]) -> list[Any]:
    from robot_controllers.bench.types import judge

    return [judge(gate, metrics.get(gate.metric)) for gate in rung.gates]
