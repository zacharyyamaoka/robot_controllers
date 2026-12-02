"""Surface bench: the UR5e with a Robotiq 2F-85 (closed, rigid) against planes of any orientation - a table, a belt, a
raised column, a slope, a vertical wall - in MuJoCo, driven through the same moteus board model and bus as every other
plant here (`Ur5ePlant` with a mounted scene). CONTRACT amendments 6-7.

    from robot_controllers.bench.surface import SCENES, run_surface, surface_metrics
    log = run_surface(SCENES["table_slide"])                    # the force admittance controller alone
    log = run_surface(SCENES["table_edge"], driver_factory=f)   # any driver, e.g. robot_skills' follow_surface
    surface_metrics(log)

- **Arm.** `Ur5ePlant`'s vendored UR5e (its truth: armature, Coulomb, viscous, 150/28 N·m caps) and its boards,
  through `model_factory`, so the dynamics are the bench's own. With `visuals=True` the Menagerie UR5e and 2F-85
  meshes are added as massless, non-colliding geoms (only for video; a test pins that the dynamics do not change).
- **Gripper.** The 2F-85 closed (`GRIPPER_*` constants from the Menagerie linkage), one rigid body of 1.05 kg with a
  rounded tip; the tool point is the fingertip (`fingertip` site), 173.4 mm out from the flange.
- **Force sensing.** A wrist F/T between flange and gripper (MuJoCo force + torque sensors at the `ft` site), as a UR5e
  e-Series has built in; reported as the external wrench on the tool in the tool frame, raw (gripper weight included),
  with white noise σ = `FT_NOISE_N` (UR5e datasheet: force precision 3.5 N, read as ~3.5 σ).
- **Bus.** UR RTDE: 500 Hz host, 1 ms each way.
- **Scenes** are planes (`SurfaceScene`: start and end on the plane, its normal, an optional edge point); the tool is held
  with z into the plane and x along the travel. Truth for the metrics is MuJoCo's own: contact normal force and the
  fingertip's true position. The driver never sees either.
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
from robot_controllers.controllers.cartesian_admittance import (
    CartesianAdmittanceConfig,
    CartesianAdmittanceController,
    rotvec,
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
    """A static box: centre (m), half sizes (m), orientation (wxyz quaternion, or a tilt about world y in deg), colour,
    and whether it is a surface (collides with the tip)."""

    name: str
    centre: tuple[float, float, float]
    half: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.25, 0.27, 0.3, 1.0)
    tilt_deg: float = 0.0
    surface: bool = True
    quat: tuple[float, float, float, float] | None = None

    def quaternion(self) -> list[float]:
        if self.quat is not None:
            return list(self.quat)
        tilt = math.radians(self.tilt_deg)
        return [math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0]


@dataclass(frozen=True)
class SurfaceScene:
    """One surface-following task on a plane: the blocks, the slide (start and end ON the plane, so the travel is in
    it), the plane's normal (out of the surface) and, when the surface ends on the way, a point on its edge.

    The tool is held with its z along -normal and its x along the travel (the closed fingers' separation axis)."""

    name: str
    title: str
    blocks: tuple[Block, ...]
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    edge_point: tuple[float, float, float] | None = None
    speed_m_s: float = 0.05
    approach_height_m: float = 0.02  # the fingertip starts this far off the surface, along the normal
    force_n: float = 10.0
    expect_step: bool = False
    hold_after_s: float = 0.6
    camera: tuple[float, float, float, float, float, float] = (0.47, 0.0, 0.17, 0.85, 105.0, -14.0)

    @property
    def n(self) -> np.ndarray:
        v = np.asarray(self.normal, float)
        return v / np.linalg.norm(v)

    @property
    def travel(self) -> np.ndarray:
        d = np.asarray(self.end, float) - np.asarray(self.start, float)
        d = d - self.n * float(self.n @ d)
        return d / np.linalg.norm(d)

    @property
    def tool_rotation(self) -> np.ndarray:
        """Tool axes in the world: x along the travel, z into the surface (-normal), y = z × x."""
        x, z = self.travel, -self.n
        return np.column_stack([x, np.cross(z, x), z])

    def height(self, p: np.ndarray) -> np.ndarray:
        """Height of points (…, 3) above the plane (along the normal), m."""
        return (np.asarray(p, float) - np.asarray(self.start, float)) @ self.n

    def on_surface(self, p: np.ndarray) -> np.ndarray:
        """Whether points (…, 3) lie over the surface (before its edge along the travel), bool."""
        p = np.asarray(p, float)
        if self.edge_point is None:
            return np.ones(p.shape[:-1], bool)
        return (p - np.asarray(self.edge_point, float)) @ self.travel < 0.0

    # the flat scenes' old fields, read by the plots
    @property
    def true_edge_x(self) -> float | None:
        return None if self.edge_point is None else float(self.edge_point[0])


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


def _rotation_to_quat(rotation: np.ndarray) -> tuple[float, float, float, float]:
    import mujoco

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation, float).reshape(9))
    return tuple(float(v) for v in quat)


def plane_normal(about_x_deg: float, about_y_deg: float) -> np.ndarray:
    """The world-up normal turned about x, then about y: n = Ry(b) Rx(a) (0, 0, 1)."""
    a, b = math.radians(about_x_deg), math.radians(about_y_deg)
    n = np.array([0.0, -math.sin(a), math.cos(a)])
    return np.array([n[0] * math.cos(b) + n[2] * math.sin(b), n[1], -n[0] * math.sin(b) + n[2] * math.cos(b)])


def plane_scene(name: str, about_x_deg: float, about_y_deg: float, *, centre=(0.45, 0.0, 0.16), edge: bool = True,
                run_on_m: float = 0.03, past_edge_m: float = 0.035, speed_m_s: float = 0.05,
                approach_height_m: float = 0.015) -> SurfaceScene:
    """A slab whose top face is the plane through `centre` with normal plane_normal(a, b), the slide in that plane
    along the travel direction (+y projected on the plane, else +x). With `edge` the slab ends `run_on_m` after the
    start along the travel and the slide goes `past_edge_m` beyond it; without, the slab runs on (the negative case)."""
    n = plane_normal(about_x_deg, about_y_deg)
    for preferred in (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])):
        u = preferred - n * float(n @ preferred)
        if np.linalg.norm(u) > 0.5:
            break
    u = u / np.linalg.norm(u)
    w = np.cross(n, u)
    c = np.asarray(centre, float)
    start = c - u * run_on_m
    slab_half_u, slab_half_w, thick = 0.06, 0.06, 0.02
    face_centre = c - u * slab_half_u if edge else c
    if not edge:
        slab_half_u = 0.12
    block = Block("slab", tuple(face_centre - n * thick), (slab_half_u, slab_half_w, thick), (0.2, 0.35, 0.45, 1.0),
                  quat=_rotation_to_quat(np.column_stack([u, w, n])))
    end = (c + u * past_edge_m) if edge else (start + u * (run_on_m + past_edge_m))
    title = f"plane {about_x_deg:+.0f}° about x, {about_y_deg:+.0f}° about y" + (" with an edge" if edge else ", no edge")
    return SurfaceScene(name, title, (block,), start=tuple(start), end=tuple(end), normal=tuple(n),
                        edge_point=tuple(c) if edge else None, expect_step=edge, speed_m_s=speed_m_s,
                        approach_height_m=approach_height_m, hold_after_s=0.4,
                        camera=(float(c[0]), float(c[1]), float(c[2]), 0.85, 105.0, -14.0))


def wall_scene(speed_m_s: float = 0.05, *, name: str = "vertical_wall", end_y: float = 0.13) -> SurfaceScene:
    """A vertical wall facing the robot (normal -x) at x = 0.56 m, ending at y = +0.08 m; slide along +y at z = 0.25 m
    to `end_y` (past the edge by default; `vertical_wall_slide` stays on the wall)."""
    wall = Block("wall", (0.58, -0.07, 0.20), (0.02, 0.15, 0.20), (0.78, 0.74, 0.66, 1.0))
    floor_slab = Block("plinth", (0.58, -0.07, 0.0), (0.06, 0.17, 0.004), (0.4, 0.4, 0.42, 1.0), surface=False)
    title = ("Vertical wall: press sideways at 10 N, slide along it, name its edge" if end_y > 0.08
             else "Vertical wall: press sideways at 10 N and slide along it (stays on the wall)")
    return SurfaceScene(name, title,
                        (wall, floor_slab), start=(0.56, -0.08, 0.25), end=(0.56, end_y, 0.25), normal=(-1.0, 0.0, 0.0),
                        edge_point=(0.56, 0.08, 0.25), expect_step=True, speed_m_s=speed_m_s,
                        camera=(0.52, 0.02, 0.24, 0.95, 205.0, -12.0))


_SLOPE = math.radians(4.0)
SCENES: dict[str, SurfaceScene] = {
    scene.name: scene
    for scene in (
        SurfaceScene(
            "table_slide", "Table slide: land on the belt and slide 25 cm at 10 N",
            _belt_blocks(0.15, 0.80, 0.10), start=(0.33, 0.0, 0.10), end=(0.58, 0.0, 0.10),
        ),
        SurfaceScene(
            "table_edge", "Table edge: slide off the end of the table",
            _belt_blocks(0.10, 0.50, 0.10), start=(0.40, 0.0, 0.10), end=(0.62, 0.0, 0.10),
            edge_point=(0.50, 0.0, 0.10), expect_step=True,
        ),
        SurfaceScene(
            "column_edge", "Column edge: land on a raised column and slide off its edge",
            _belt_blocks(0.15, 0.80, 0.05)
            + (Block("column", (0.45, 0.0, 0.05 + 0.04), (0.04, 0.04, 0.04), (0.85, 0.45, 0.15, 1.0)),),
            start=(0.45, 0.0, 0.13), end=(0.60, 0.0, 0.13), edge_point=(0.49, 0.0, 0.13), expect_step=True,
        ),
        SurfaceScene(
            "slope", "Gentle slope (no step): a 4° ramp the tool must follow without naming a step",
            (Block("ramp", (0.47, 0.0, 0.08), (0.30, 0.25, 0.02), (0.2, 0.35, 0.45, 1.0), tilt_deg=4.0),),
            start=(0.33, 0.0, 0.08 + 0.02 / math.cos(_SLOPE) + 0.14 * math.tan(_SLOPE)),
            end=(0.60, 0.0, 0.08 + 0.02 / math.cos(_SLOPE) - 0.13 * math.tan(_SLOPE)),
            normal=(math.sin(_SLOPE), 0.0, math.cos(_SLOPE)),
        ),
        wall_scene(),
        wall_scene(name="vertical_wall_slide", end_y=0.06),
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
        quat = block.quaternion()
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


IK_SEEDS: tuple[tuple[float, ...], ...] = (
    (math.pi, -1.3, 1.8, -2.07, -1.5708, 0.0),     # tool down over +x
    (math.pi, -1.0, 1.6, -0.6, 1.5708, 0.0),       # tool forward (+x), wrist up
    (math.pi, -1.4, 1.9, -0.5, -1.5708, 0.0),
    (2.6, -1.2, 1.7, -1.2, -1.2, 0.5),
    (3.6, -1.2, 1.7, -1.2, -2.0, -0.5),
)


def solve_ik(model: Any, position: np.ndarray, rotation: np.ndarray = DOWN,
             seed_q: tuple[float, ...] | None = None, iterations: int = 400) -> np.ndarray:
    """Joint angles that put the fingertip at `position` with `rotation` (damped least squares from each of IK_SEEDS,
    or `seed_q`; the closest solution wins, wrapped into (-pi, pi])."""
    kinematics = SceneKinematics(model)
    best, best_miss = None, math.inf
    for seed in ((seed_q,) if seed_q is not None else IK_SEEDS):
        q = np.array(seed, dtype=float)
        for _ in range(iterations):
            p, r, j = kinematics(q)
            error = np.concatenate([position - p, rotvec(rotation @ r.T)])
            if np.linalg.norm(error) < 1e-10:
                break
            q = q + j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), error)
        # WHY wrap: the joints are limited to +-2 pi (elbow +-pi), and the base faces -x at pan 0 (the scenes are at +x)
        q = (q + math.pi) % (2.0 * math.pi) - math.pi
        p, r, _ = kinematics(q)
        miss = float(np.linalg.norm(position - p) + 0.1 * np.linalg.norm(rotvec(rotation @ r.T)))
        if miss < best_miss - 1e-9:
            best, best_miss = q, miss
    return best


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
        n = self.surface_scene.n
        slip = velocity[3:] - n * float(n @ velocity[3:])  # the tip's slip in the surface's plane
        speed = float(np.linalg.norm(slip))
        force = np.zeros(3)
        if normal_force > 0.0 and speed > 1e-9:
            force = -SURFACE_FRICTION * normal_force * math.tanh(speed / FRICTION_SLIP_M_S) * slip / speed
        lever = data.site_xpos[site] - data.xipos[body]
        data.xfrc_applied[body, :3] = force
        data.xfrc_applied[body, 3:] = np.cross(lever, force)
        return force


# ── the episode ────────────────────────────────────────────────────────────────────────────────────────────────


def slide_path(scene: SurfaceScene, sample_s: float = 0.02, dwell_s: float = 0.0) -> PoseTrajectory:
    """A straight slide from start to end at the scene's speed, the tool held at scene.tool_rotation, the whole path
    lifted `approach_height_m` off the plane along its normal (along the normal a force law takes over). `dwell_s`:
    hold the start that long first (time to land when the path is driven by time)."""
    lift = scene.n * scene.approach_height_m
    start, end = np.asarray(scene.start, float) + lift, np.asarray(scene.end, float) + lift
    duration = float(np.linalg.norm(end - start)) / scene.speed_m_s
    steps = max(2, int(math.ceil(duration / sample_s)) + 1)
    t = np.linspace(0.0, duration, steps)
    w = t / duration
    # WHY minimum-jerk timing: the tangential start and stop are smooth, so the force loop is not kicked
    blend = 10 * w**3 - 15 * w**4 + 6 * w**5
    positions = start + blend[:, None] * (end - start)
    if dwell_s > 0.0:
        t = np.concatenate([[0.0], t + dwell_s])
        positions = np.vstack([start, positions])
    quat_wxyz = _mat_to_quat(scene.tool_rotation)
    quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
    return PoseTrajectory(t=t, positions=positions, orientations=np.tile(quat_xyzw, (len(t), 1)))


def admittance_config(scene: SurfaceScene, model: Any, **overrides: Any) -> CartesianAdmittanceConfig:
    """The general controller's config on this scene's arm: its kinematics and gravity, the scene's set force."""
    base = CartesianAdmittanceConfig(kinematics=SceneKinematics(model), feedforward=SceneGravity(model),
                                     force_n=scene.force_n)
    return replace(base, **overrides) if overrides else base


def press_and_slide(scene: SurfaceScene, model: Any, **overrides: Any) -> CartesianAdmittanceController:
    """The controller alone (no skill): the slide path in time with force along the scene's normal from the start, a
    2 s dwell to land first. Its approach is the admittance itself (no force yet: it moves in at force / D)."""
    config = admittance_config(scene, model, force_axis=tuple(scene.n), **overrides)
    return CartesianAdmittanceController(slide_path(scene, dwell_s=2.0), config, joint_names=UR5E_JOINTS)


def ik_feasible(model: Any, scene: SurfaceScene, tolerance_m: float = 1e-5) -> tuple[bool, str]:
    """Whether the UR5e reaches the slide's start and end (lifted) at the scene's tool orientation within joint limits,
    and why not."""
    reasons = []
    for label, point in (("start", scene.start), ("end", scene.end)):
        target = np.asarray(point, float) + scene.n * scene.approach_height_m
        q = solve_ik(model, target, scene.tool_rotation)
        p, r, _ = SceneKinematics(model)(q)
        miss = float(np.linalg.norm(p - target)) + 0.1 * float(np.linalg.norm(rotvec(scene.tool_rotation @ r.T)))
        lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]
        if miss > tolerance_m:
            reasons.append(f"{label}: no IK solution at that orientation (best misses by {miss * 1e3:.1f} mm-equiv)")
        elif np.any(q < lo) or np.any(q > hi):
            reasons.append(f"{label}: the solution is outside a joint range")
        else:
            hit = arm_hits_scene(model, q)
            if hit:
                reasons.append(f"{label}: the arm passes through the {hit} (the arm's links have no contacts in this sim)")
    return (not reasons), "; ".join(reasons)


def arm_hits_scene(model: Any, q: np.ndarray, clearance_m: float = 0.0) -> str | None:
    """The name of a scene block an arm link (the vendored capsules) or the gripper's pad blocks intersect at q, or None.
    WHY a check of our own: the arm's geoms do not collide in this sim, so an unreachable-without-crashing plane would
    otherwise run as if the arm passed through it."""
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    tip = model.geom("tip").id
    arm = [g for g in range(model.ngeom) if model.geom_bodyid[g] != 0 and g != tip
           and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH]
    scene = [g for g in range(model.ngeom) if model.geom_bodyid[g] == 0 and model.geom_conaffinity[g]]
    fromto = np.zeros(6)
    for b in scene:
        for g in arm:
            if mujoco.mj_geomDistance(model, data, g, b, 0.05, fromto) < clearance_m:
                return model.geom(b).name
    return None


@dataclass
class SurfaceLog:
    scene: SurfaceScene
    t: np.ndarray
    rows: dict[str, np.ndarray]
    events: list[Any]
    status: str
    message: str
    frames: list[np.ndarray] = field(default_factory=list)
    frame_t: list[float] = field(default_factory=list)


def run_surface(scene: SurfaceScene, *, driver_factory: Any = None, seed: int = 0, visuals: bool = False,
                render: tuple[int, int] | None = None, fps: float = 30.0, max_duration_s: float = 40.0,
                on_frame: Any = None) -> SurfaceLog:
    """Run a driver on `scene` through the UR5e board loop at the RTDE rate, until it is no longer running plus the
    scene's hold time (or `max_duration_s`).

    `driver_factory(scene, model) -> driver`; a driver has `observe_wrench(wrench)`, `tick(state, dt) -> (command, _)`,
    `status`, `message`, and optionally `diagnostics()` (numbers are logged per tick) and `events`. Default: the
    controller alone, `press_and_slide`. `render=(width, height)` records frames at `fps` of the real simulation
    (offscreen, MUJOCO_GL=egl), kept in the log or handed to `on_frame(image, t)`."""
    import mujoco

    plant = SurfacePlant(scene, visuals=visuals, seed=seed)
    model = plant._factory(0.0, UR5E_TRUTH)
    start = np.asarray(scene.start, float) + scene.n * scene.approach_height_m
    start_q = solve_ik(model, start, scene.tool_rotation)
    driver = (driver_factory or press_and_slide)(scene, model)
    timing = RTDE_TIMING
    plant.reset(Scene(start_q=tuple(float(v) for v in start_q)), seed, timing=timing, duration_s=max_duration_s + 1.0)
    renderer = camera = None
    if render is not None:
        renderer = mujoco.Renderer(plant.model, render[1], render[0])
        camera = mujoco.MjvCamera()
        cx, cy, cz, distance, azimuth, elevation = scene.camera
        camera.lookat[:] = (cx, cy, cz)
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    period = timing.period_s
    rows: dict[str, list[float]] = {}
    frames: list[np.ndarray] = []
    frame_t: list[float] = []
    next_frame = 0.0
    previous = None
    stopped_at = None
    try:
        for k in range(int(max_duration_s / period)):
            wake = k * period
            plant.advance(wake)
            truth_n = plant.contact_truth()
            plant.apply_friction(truth_n)
            state = plant.read()
            driver.observe_wrench(plant.read_wrench())
            dt = 0.0 if previous is None else wake - previous
            previous = wake
            command, _ = driver.tick(state.joint_state(), dt)
            command = command.replace(header=command.header.replace(stamp=wake), state_stamp=state.header.stamp,
                                      state_seq=state.seq)
            plant.write(command)
            tip = plant.fingertip()
            values = {"t": wake, "contact_truth_n": truth_n, "tip_x": tip[0], "tip_y": tip[1], "tip_z": tip[2],
                      "tip_height_m": float(scene.height(tip)), "tip_s_m": float((tip - np.asarray(scene.start)) @ scene.travel),
                      "over_surface": float(scene.on_surface(tip)), "running": float(driver.status == "running")}
            diag = driver.diagnostics() if hasattr(driver, "diagnostics") else {}
            values.update({key: float(v) for key, v in diag.items() if isinstance(v, (int, float))})
            for key in set(rows) | set(values):
                rows.setdefault(key, [math.nan] * k).append(values.get(key, math.nan))
            if renderer is not None and wake + 1e-9 >= next_frame:
                renderer.update_scene(plant.data, camera)
                if on_frame is not None:
                    on_frame(renderer.render(), wake)
                else:
                    frames.append(renderer.render().copy())
                    frame_t.append(wake)
                next_frame += 1.0 / fps
            if driver.status != "running" and stopped_at is None:
                stopped_at = wake
            if stopped_at is not None and wake >= stopped_at + scene.hold_after_s:
                break
    finally:
        if renderer is not None:
            renderer.close()
    arrays = {name: np.asarray(values) for name, values in rows.items()}
    return SurfaceLog(scene, arrays["t"], arrays, list(getattr(driver, "events", [])), driver.status, driver.message,
                      frames, frame_t)


# ── the metrics and the rungs (the ruler; frozen with the acceptance tests) ──────────────────────────────────────


def _payload(event: Any) -> dict:
    return event.payload if hasattr(event, "payload") else event


def surface_metrics(log: SurfaceLog) -> dict[str, float | int | None]:
    """What the rungs gate on, from MuJoCo's truth (contact force, the fingertip) and the driver's named events.

    The slide window runs from 0.3 s after the first true contact to the last good contact before a named step, else
    to when the driver stopped running (or the end)."""
    r, t, scene = log.rows, log.t, log.scene
    contact = r["contact_truth_n"] > 0.5
    steps = [e for e in log.events if getattr(e, "name", None) == "surface_step"]
    first_step = steps[0] if steps else None
    final_step = steps[-1] if steps else None
    out: dict[str, float | int | None] = {
        "contacted": int(contact.any()),
        "steps_named": len(steps),
        "force_peak_n": float(np.max(r["contact_truth_n"])) if len(t) else None,
        "aborted": int(log.status == "aborted"),
        "duration_s": float(t[-1]) if len(t) else None,
    }
    if contact.any():
        t0 = float(t[np.argmax(contact)]) + 0.3
        if first_step is not None:
            t1 = float(_payload(first_step)["last_contact_t_s"])
        else:
            stopped = np.flatnonzero(r["running"] < 0.5)
            t1 = float(t[stopped[0]]) if len(stopped) else float(t[-1])
        window = (t >= t0) & (t <= t1)
        truth = r["contact_truth_n"][window]
        out["slide_s"] = float(t1 - t0)
        out["contact_fraction_pct"] = float(100.0 * np.mean(truth > 0.5)) if truth.size else None
        out["force_rms_error_n"] = float(np.sqrt(np.mean((truth - scene.force_n) ** 2))) if truth.size else None
        out["force_mean_n"] = float(np.mean(truth)) if truth.size else None
        out["slide_distance_mm"] = float(1e3 * np.ptp(r["tip_s_m"][window])) if truth.size else None
    if final_step is not None:
        p = _payload(final_step)
        edge = np.asarray(p["edge_xyz_m"], float)
        out["edge_s_mm"] = float(1e3 * (edge - np.asarray(scene.start)) @ scene.travel)
        out["edge_x_mm"] = float(1e3 * edge[0])
        if scene.edge_point is not None:
            out["edge_error_mm"] = float(1e3 * abs((edge - np.asarray(scene.edge_point)) @ scene.travel))
        after = t >= float(_payload(first_step)["last_contact_t_s"])
        # how far the fingertip went below the plane it left, after it left it (the bounded drop)
        out["drop_below_surface_mm"] = float(1e3 * max(0.0, -np.min(r["tip_height_m"][after])))
        out["step_kind"] = p["kind"]
        out["detect_delay_s"] = float(first_step.time_s - float(_payload(first_step)["last_contact_t_s"]))
    if first_step is not None and first_step is not final_step:
        first = np.asarray(_payload(first_step)["edge_xyz_m"], float)
        if scene.edge_point is not None:
            out["first_edge_error_mm"] = float(1e3 * abs((first - np.asarray(scene.edge_point)) @ scene.travel))
    return out


@dataclass(frozen=True)
class SurfaceRung:
    """One rung: a scene and its gates. Frozen before tuning; a driver that fails one is a finding, never a reason to
    move the number."""

    id: str
    scene: str
    gates: tuple[Any, ...]

    @property
    def title(self) -> str:
        return SCENES[self.scene].title


def keeps_contact_gates() -> tuple[Any, ...]:
    from robot_controllers.bench.types import Gate

    return (
        Gate("contact_fraction_pct", ">=", 99.0, "the tool left the surface while it should have been sliding on it"),
        Gate("force_peak_n", "<=", 25.0, "an impact or a press well above the 10 N set force"),
        Gate("aborted", "==", 0, "the force limit tripped"),
    )


def _controller_rungs() -> tuple[SurfaceRung, ...]:
    from robot_controllers.bench.types import Gate

    # SF1's gates (frozen 2026-12-01), now on the controller alone: it holds the set force while the path slides it
    return (
        SurfaceRung("AC1.PressAndSlide", "table_slide", keeps_contact_gates() + (
            Gate("force_rms_error_n", "<=", 3.0, "the normal force wandered off its 10 N set point"),
            Gate("slide_distance_mm", ">=", 240.0, "it did not slide the 250 mm path"),
        )),
        # WHY vertical_wall_slide (fixed 2026-12-01 at the rung's first run, before any tuning): it was first defined on
        # vertical_wall, whose path runs past the wall's edge, so the controller alone (which has no step logic, by
        # design) left the wall and the contact gate measured the scene, not the controller (65 % contact)
        SurfaceRung("AC2.WallPressAndSlide", "vertical_wall_slide", keeps_contact_gates() + (
            Gate("force_rms_error_n", "<=", 3.0, "the sideways force wandered off its 10 N set point"),
            Gate("slide_distance_mm", ">=", 120.0, "it did not slide 140 mm along the wall"),
        )),
    )


CONTROLLER_RUNGS: tuple[SurfaceRung, ...] = _controller_rungs()


def judge_rung(rung: SurfaceRung, metrics: dict[str, Any]) -> list[Any]:
    from robot_controllers.bench.types import judge

    return [judge(gate, metrics.get(gate.metric)) for gate in rung.gates]
