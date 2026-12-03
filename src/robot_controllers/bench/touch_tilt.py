"""Tilted-hand touch: the same fingertip point, the hand rotated about a horizontal axis, still descending in z.

Zach, 2026-12-03 (daily note, "Lowering Contact Force"): *"instead of going straight down in Z ... keep the fingers at
the same locations but you tilt the hand slightly ... the wrist itself is actually much lower inertia ... tilting gives
you translation ... you can absorb more of the contact in W1"*.

What changes against the force-limited Z study (`touch_explore`, docs/force_limited_z.md): only the pose. A tilted
pose `<base>~<axis><±deg>` (e.g. `R2~r+20`) keeps the claw tip sphere's centre where the base pose has it (so the
same belt height and the same item point) and turns the tool site's rotation by `deg` about a world-horizontal axis
through it: `r` the radial axis (base → tip, horizontal), `t` the tangential one (ẑ × radial). The descent, scenes,
controllers, watch, gates and metrics are the frozen ones (`touch`, `touch_explore`), imported. The tilted poses are
registered into `touch.REAL_POSES` on first use (`register`), so every frozen helper that resolves a pose by name resolves them.

One frozen helper is re-pointed, opt-in (`install_tip_item`, called by the runner's workers): `touch.touch_scene` centres the early item on the *tool site's* xy, which moves when
the hand tilts (by up to ~9 cm at 30°, past the 6 cm item). Here the item is centred on the tip's xy for every pose
(identical for an untilted pose to within the site-to-tip offset; the base poses are re-run here, so rows compare
like with like).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from robot_controllers.bench import touch, touch_explore
from robot_controllers.bench.touch_explore import ExploreEpisode

BASE_POSES = ("R1", "R2", "R3")
AXES = ("r", "t")
OUT_DIR = Path("results/touch_tilt")


# ── tilted poses ──────────────────────────────────────────────────────────────────────────────────────────


def _axis_rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    angle = math.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def tip_centre(q: Any) -> np.ndarray:
    """The claw tip sphere's centre (world, m) at drive angles q."""
    from robot_controllers.bench.fivebar import _claw_tip

    position, rotation = touch._posed_site(q)
    tip, _ = _claw_tip()
    return position + rotation @ tip


def horizontal_axes(base: str) -> dict[str, np.ndarray]:
    centre = tip_centre(touch.touch_pose(base).grasp_q)
    radial = np.array([centre[0], centre[1], 0.0]) / float(np.linalg.norm(centre[:2]))
    return {"r": radial, "t": np.cross([0.0, 0.0, 1.0], radial)}


def tilted_name(base: str, axis: str, degrees: float, flip: bool = False) -> str:
    return base if degrees == 0 and not flip else f"{base}~{axis}{degrees:+g}{'f' if flip else ''}"


def parse(name: str) -> tuple[str, str | None, float]:
    if "~" not in name:
        return name, None, 0.0
    base, rest = name.split("~")
    return base, rest[0], float(rest[1:].rstrip("f"))


def flipped(name: str) -> bool:
    """`…f`: the claw turned 180° about its own down axis first (w3 moved by π toward 0). WHY: Dec 2 rule, a w3 near
    its range end flips the grasp 180° (the two-finger claw is symmetric), never slack."""
    return name.endswith("f")


def tilted_grasp_q(base: str, axis: str, degrees: float, flip: bool = False) -> np.ndarray:
    """Drive angles with the tip centre at the base pose's and the site rotated `degrees` about the axis (after the
    optional 180° flip about the claw's down axis)."""
    from robot_controllers.bench.fivebar import CLAW_DOWN_AXIS, _claw_tip

    pose = touch.touch_pose(base)
    tip, _ = _claw_tip()
    centre = tip_centre(pose.grasp_q)
    start = np.asarray(pose.rotation)
    q = np.asarray(pose.grasp_q, float)
    if flip:
        start = start @ _axis_rotation(CLAW_DOWN_AXIS, 180.0)
        q = q.copy()
        q[5] -= math.copysign(math.pi, q[5])
        q = touch.solve_pose(centre - start @ tip, start, q)
    # walk the tilt in 5° steps so the IK stays on the start's branch
    steps = max(1, int(math.ceil(abs(degrees) / 5.0)))
    for k in range(1, steps + 1):
        r_k = _axis_rotation(horizontal_axes(base)[axis], degrees * k / steps) @ start
        q = touch.solve_pose(centre - r_k @ tip, r_k, q)
    return q


def register(name: str) -> None:
    """Put a tilted pose into `touch.REAL_POSES` (its grasp_q from IK; the real-run fields copied from the base,
    recorded only)."""
    if name in touch.REAL_POSES:
        return
    base, axis, degrees = parse(name)
    entry = dict(touch.REAL_POSES[base])
    entry["grasp_q"] = tuple(float(v) for v in tilted_grasp_q(base, axis, degrees, flipped(name)))
    entry["tilt"] = {"base": base, "axis": axis, "degrees": degrees, "flip": flipped(name)}
    touch.REAL_POSES[name] = entry


# ── the item under the tip ────────────────────────────────────────────────────────────────────────────────

_frozen_touch_scene = touch.touch_scene


def touch_scene_tip_item(episode: touch.TouchEpisode) -> Any:
    scene = _frozen_touch_scene(episode)
    if episode.scene != "item_early":
        return scene
    from robot_controllers.bench.fivebar import FivebarContact
    from robot_controllers.bench.touch import ContactItem

    pose = touch.touch_pose(episode.pose)
    centre = tip_centre(pose.grasp_q)
    item = ContactItem((float(centre[0]), float(centre[1])), touch.ITEM_SIZE_XY_M, touch.ITEM_HEIGHT_M)
    contact = scene.extras["contact"]
    extras = dict(scene.extras)
    extras["contact"] = FivebarContact(contact.belt_top_z_m, item=item, post=None)
    return replace(scene, extras=extras)


def install_tip_item() -> None:
    """Re-point `touch.touch_scene` to `touch_scene_tip_item` in this process. Opt-in (the tilt runner's workers call
    it) so importing this module never changes the frozen study."""
    touch.touch_scene = touch_scene_tip_item


# ── static screen ─────────────────────────────────────────────────────────────────────────────────────────


def static_row(name: str) -> dict[str, Any]:
    """At the grasp: the tip's z lever per drive, the static vertical force at which each drive's gear reaches its
    rating (gravity aside: rated / |L_i|), and the boards' vertical tip stiffness."""
    from robot_controllers.bench.touch_explore import FIVEBAR_GEAR_RATINGS, FIVEBAR_JOINTS, fivebar_board_config

    register(name)
    pose = touch.touch_pose(name)
    lever = touch_explore.tip_lever(pose.grasp_q)
    kp = np.asarray(fivebar_board_config().kp_nm_rad, float)
    rated = np.array([FIVEBAR_GEAR_RATINGS[j].rated_nm for j in FIVEBAR_JOINTS])
    with np.errstate(divide="ignore"):
        force_at_rating = np.where(np.abs(lever) > 1e-9, rated / np.abs(lever), np.inf)
    base, axis, degrees = parse(name)
    return {
        "pose": name, "base": base, "axis": axis, "degrees": degrees,
        "grasp_q_deg": np.degrees(pose.grasp_q).round(2).tolist(),
        "delta_q_deg": (np.degrees(np.asarray(pose.grasp_q) - touch.touch_pose(base).grasp_q)).round(2).tolist(),
        "lever_mm_per_rad": (1000 * lever).round(2).tolist(),
        "force_at_rating_n": {j: (None if not np.isfinite(f) else round(float(f), 1))
                              for j, f in zip(FIVEBAR_JOINTS, force_at_rating)},
        "wrist_force_at_rating_n": round(float(force_at_rating[3:].min()), 1),
        "limiting_wrist": FIVEBAR_JOINTS[3 + int(np.argmin(force_at_rating[3:]))],
        "tip_stiffness_n_mm": round(float(1.0 / np.sum(lever**2 / kp)) / 1000.0, 3),
        "tip_error_mm": round(1000 * float(np.linalg.norm(tip_centre(pose.grasp_q)
                                                         - tip_centre(touch.touch_pose(base).grasp_q))), 4),
    }


# ── the run ───────────────────────────────────────────────────────────────────────────────────────────────


def _job(episode: ExploreEpisode) -> dict[str, Any]:
    install_tip_item()
    register(episode.pose)
    started = time.perf_counter()
    try:
        log, plant = touch_explore.run_explore_episode(episode)
        row = touch_explore.explore_row(episode, log, plant)
    except Exception as error:  # noqa: BLE001 - a failed episode is a finding
        row = {**asdict(episode), "key": episode.key, "metrics": {}, "failed": f"{type(error).__name__}: {error}"}
    row["wall_s"] = round(time.perf_counter() - started, 2)
    row["tilt"] = {**dict(zip(("base", "axis", "degrees"), parse(episode.pose))), "flip": flipped(episode.pose)}
    return row


def run(which: Sequence[ExploreEpisode], out: Path, workers: int) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(line)["key"] for line in rows_path.read_text().splitlines() if line.strip()}
    todo = [e for e in which if e.key not in done]
    print(f"touch tilt: {len(todo)} to run, {len(done)} done, {workers} workers", flush=True)
    started = time.perf_counter()
    with rows_path.open("a") as sink, ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(_job, e) for e in todo]
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            sink.write(json.dumps(touch._json_safe(row), separators=(",", ":")) + "\n")
            sink.flush()
            if count % 10 == 0 or row.get("failed"):
                print(f"  [{count}/{len(todo)}] {time.perf_counter() - started:.0f} s {row['key']}"
                      f" {row.get('failed') or ''}", flush=True)
    return rows_path


def tilt_names(degrees: Sequence[float]) -> list[str]:
    return [tilted_name(b, a, d) for b in BASE_POSES for a in AXES for d in degrees if d != 0] + list(BASE_POSES)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("static", "run"))
    parser.add_argument("--degrees", default="-30,-20,-10,10,20,30")
    parser.add_argument("--poses", default="")
    parser.add_argument("--controllers", default="stiff_today")
    parser.add_argument("--speeds", default="50,100,150,200")
    parser.add_argument("--scenes", default="free,belt,item_early")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args(argv)
    names = args.poses.split(",") if args.poses else tilt_names([float(d) for d in args.degrees.split(",")])
    out = Path(args.out)
    if args.what == "static":
        rows = []
        for name in names:
            try:
                rows.append(static_row(name))
            except ValueError as error:
                rows.append({"pose": name, "failed": str(error)})
            print(json.dumps({k: rows[-1].get(k) for k in ("pose", "wrist_force_at_rating_n", "limiting_wrist",
                                                          "tip_stiffness_n_mm", "tip_error_mm", "failed")}),
                  flush=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "static.json").write_text(json.dumps(rows, indent=1))
        return 0
    which = []
    for controller in args.controllers.split(","):
        for scene in args.scenes.split(","):
            for name in names:
                for speed in (float(s) for s in args.speeds.split(",")):
                    for reaction in (("none",) if scene == "free" else ("watch_lift",)):
                        which.append(ExploreEpisode(controller, "rigid_body", "cruise", scene, speed, name, reaction))
    run(which, out, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
