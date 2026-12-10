"""`robot-controllers` command line.

    robot-controllers run [--box SLUG] [--controller NAME ...] [--rung ID ...] [--seeds 0 1] [--workers N]
    robot-controllers wandb [--views] [--verify] [--weave] [--allow-dirty] [--dry-run]
    robot-controllers layouts [--ff MODEL ...] [--fb MODEL ...] [--rung ID ...] [--lookahead-ms 0 5.5]
                              [--seeds 0] [--workers N]
    robot-controllers study [--arm planar_arm|ur5e ...] [--dimension rate|speed|... ...] [--workers N]
    robot-controllers touch [--workers 2] [--subset] [--out PATH] [--no-sidecar]
    robot-controllers legsweep [--stage middle|full|both] [--workers 2] [--leg-file PATH] [--run-id ID]
    robot-controllers calibrate [--arm planar_arm] [--target calibration] [--rate 100] [--method xcorr|sweep]
                                [--bus-ms 2 8] [--jitter-ms 0] [--nominal-ms 5.5] [--tolerance-ms 2] [--json]
    robot-controllers grade [--arm A ...] [--config P4s ...] [--workers 2] [--fresh] [--no-wait] [--requests]
    robot-controllers recommend --arm bam_fivebar --rate 50 [--ff rigid_body] [--ff-error 0.1]
                                [--objective accuracy|impact|collision_detection|cost] [--bus datasheet|rig|ideal]
                                [--bus-ms 1.25 2.5 ...] [--jitter-ms 0] [--gains 1] [--speed nominal] [--joints N]
                                [--no-board-pd] [--no-per-tick-gains] [--no-ff-field] [--max-rate 1000] [--json]
    robot-controllers bringup [--out PATH]
    robot-controllers a-to-b [--out PATH]
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robot-controllers")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the ladder and write results/<box>/results.json")
    run.add_argument("--box", action="append", help="box slug (default: every box with a ladder)")
    run.add_argument("--controller", action="append", help="controller name (default: every built one)")
    run.add_argument("--rung", action="append", help="rung id (default: the whole ladder)")
    run.add_argument("--seeds", type=int, nargs="+", default=[0])
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--no-trace", action="store_true")

    sub.add_parser("wandb", help="log results to W&B (one project per box)", add_help=False)

    layouts = sub.add_parser(
        "layouts", help="sweep every (feed-forward, feedback) layout and write results/layouts/results.json"
    )
    layouts.add_argument("--ff", action="append", help="feed-forward model (default: every one)")
    layouts.add_argument("--fb", action="append", help="feedback model (default: every one)")
    layouts.add_argument("--rung", action="append", help="rung id (default: R1 R2 R4 R6 R8 and both R9)")
    layouts.add_argument("--lookahead-ms", type=float, nargs="+", help="default: 0 and the bus delay")
    layouts.add_argument("--seeds", type=int, nargs="+", default=[0])
    layouts.add_argument("--workers", type=int, default=1, help="processes (default 1: uncontended costs)")

    study = sub.add_parser(
        "study",
        help="rate, speed, lookahead, jitter, stagger and sync on both arms -> results/study/results.json",
    )
    study.add_argument("--arm", action="append", help="planar_arm or ur5e (default: both)")
    study.add_argument("--dimension", action="append", help="rate, speed, rate_speed, lookahead, jitter, "
                       "stagger, sync (default: all)")
    study.add_argument("--workers", type=int, default=1, help="processes (default 1: uncontended costs)")

    touch = sub.add_parser(
        "touch",
        help="the five-bar touch ladder (amendment 9, round 2): 726 touch + 80 sweep episodes -> "
        "results/touch/results.json, traces in /archive/datasets/robot_controllers/touch/<run_id>/",
    )
    touch.add_argument("--workers", type=int, default=1, help="processes (at most 2: amendment 5.10)")
    touch.add_argument("--subset", action="store_true",
                       help="the small rung first: ~20 touch episodes (every scene, 20 and 100 mm/s, 20 N/mm, both "
                       "reactions, every controller) and four sweep groups")
    touch.add_argument("--out", help="ledger path (default results/touch/results.json; --subset: results.subset.json)")
    touch.add_argument("--no-sidecar", action="store_true", help="do not write the trace sidecar")

    legsweep = sub.add_parser(
        "legsweep",
        help="the real-leg speed sweep (docs/real_leg_sweep.md): the pick loop's real legs at 0.1-2x their flown "
        "speed -> results/real_leg_sweep/results.json (middle rung: results.middle.json)",
    )
    legsweep.add_argument("--stage", choices=("middle", "full", "both"), default="both",
                          help="middle = 5 legs x 0.1, 1, 2; full = every leg x 7 fractions; both = middle then full")
    legsweep.add_argument("--workers", type=int, default=2, help="processes (at most 2)")
    legsweep.add_argument("--leg-file", help="the legs (default data/real_leg_sweep/real_legs_1202.npz)")
    legsweep.add_argument("--run-id", help="reuse a run id (resumes its row streams)")
    legsweep.add_argument("--out-dir", help="ledger directory (default results/real_leg_sweep)")
    legsweep.add_argument("--export-legs", action="store_true",
                          help="(needs /archive) re-cut the leg file from the run folders and exit")

    calibrate = sub.add_parser(
        "calibrate",
        help="measure the twin's bus delay with the calibration routine and compare it with the datasheet",
    )
    calibrate.add_argument("--arm", default="planar_arm", help="a registered arm (default planar_arm)")
    calibrate.add_argument("--target", default="calibration",
                           help="the arm's target to run: calibration (default), path@nominal, path@fast, ...")
    calibrate.add_argument("--rate", type=float, help="host rate, Hz (default: the target's, 100)")
    calibrate.add_argument("--method", choices=("xcorr", "sweep"), default="xcorr")
    calibrate.add_argument("--bus-ms", type=float, nargs="+",
                           help="the twin's true command delay, one value or one per joint (default: the target's)")
    calibrate.add_argument("--jitter-ms", type=float, default=0.0, help="the twin's bus jitter, +- ms")
    calibrate.add_argument("--nominal-ms", type=float, nargs="+",
                           help="the nominal to compare with (default: the fdcanusb datasheet stagger, §5.4)")
    calibrate.add_argument("--tolerance-ms", type=float, default=2.0)
    calibrate.add_argument("--friction", action="store_true",
                           help="xcorr: fit the dry friction's look-alike out (the bus, not the best lookahead)")
    calibrate.add_argument("--seed", type=int, default=0)
    calibrate.add_argument("--json", action="store_true", help="print the Calibration as JSON")

    grade = sub.add_parser(
        "grade", help="grade the population on every scenario of every arm -> results/grade/results.json"
    )
    grade.add_argument("--arm", action="append", help="a registered arm (default: every one)")
    grade.add_argument("--config", action="append", help="a population config (default: all sixteen)")
    grade.add_argument("--workers", type=int, default=2, help="processes (at most 2 on the rig's PC)")
    grade.add_argument("--fresh", action="store_true", help="ignore rows already in results/grade/partial.jsonl")
    grade.add_argument("--no-wait", action="store_true",
                       help="stop instead of waiting when the real arm is powered (rerun resumes)")
    grade.add_argument("--requests", action="store_true",
                       help="also write the real stations' run requests (results/grade/requests/)")

    rec = sub.add_parser("recommend", help="the best controller for your setup, from the graded ledger")
    rec.add_argument("--arm", required=True, help="the arm (one the ledger has not graded needs --joints)")
    rec.add_argument("--rate", type=float, required=True, help="host rate, Hz")
    rec.add_argument("--ff", default="rigid_body",
                     help="the feed-forward you have: none, trajectory, gravity, rigid_body, rigid_body_coulomb")
    rec.add_argument("--ff-error", type=float, default=0.1, help="how wrong your model is (0.1 = 10 %%)")
    rec.add_argument("--objective", default="accuracy", help="accuracy, impact, collision_detection or cost")
    rec.add_argument("--bus", choices=("datasheet", "rig", "ideal"), default="datasheet",
                     help="datasheet (fdcanusb, joint order; default), rig (seven boards in ~15.5 ms) or ideal 5.5 ms")
    rec.add_argument("--bus-ms", type=float, nargs="+", help="your command delay, one value or one per joint")
    rec.add_argument("--jitter-ms", type=float, default=0.0)
    rec.add_argument("--gains", type=float, default=1.0, help="your board gains relative to the arm's nominal")
    rec.add_argument("--speed", default="nominal", choices=("slow", "nominal", "fast"))
    rec.add_argument("--joints", type=int, help="joint count (an arm the ledger has not seen)")
    rec.add_argument("--no-board-pd", action="store_true", help="the driver cannot close a PD itself")
    rec.add_argument("--no-per-tick-gains", action="store_true", help="the driver takes no new gains per command")
    rec.add_argument("--no-ff-field", action="store_true", help="the driver takes no feed-forward torque")
    rec.add_argument("--max-rate", type=float, default=1000.0, help="the fastest the driver may be commanded, Hz")
    rec.add_argument("--json", action="store_true")

    bringup = sub.add_parser(
        "bringup",
        help="the pendulum bring-up checks (the hold rung, gravity compensation) -> results/bringup_pendulum/results.json",
    )
    bringup.add_argument("--out", help="write the ledger here instead")

    a_to_b = sub.add_parser(
        "a-to-b",
        help="the pendulum point-to-point rung, calibrated vs nominal -> results/a_to_b_pendulum/results.json",
    )
    a_to_b.add_argument("--out", help="write the ledger here instead")

    args, rest = parser.parse_known_args(argv)
    if args.command == "wandb":
        from robot_controllers.tracking.wandb_log import main as wandb_main

        return wandb_main(rest) or 0
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "bringup":
        return _bringup(args)
    if args.command == "a-to-b":
        return _a_to_b(args)
    if args.command == "calibrate":
        return _calibrate(args)
    if args.command == "touch":
        return _touch(args)
    if args.command == "legsweep":
        return _legsweep(args)
    if args.command == "grade":
        return _grade(args)
    if args.command == "recommend":
        return _recommend(args)
    if args.command == "study":
        from robot_controllers.bench import study as study_module

        document = study_module.run_study(
            arms=args.arm or study_module.ARMS,
            dimensions=args.dimension or study_module.DIMENSIONS,
            workers=args.workers,
        )
        path = study_module.write_study(document)
        generated = document["generated"]
        print(f"wrote {path}: {generated['episodes']} episodes in {generated['wall_s']} s")
        for arm, summary in document["summary"].items():
            rate = summary.get("rate") or {}
            if rate:
                print(f"  {arm}: {rate['layout']} - {rate['why']}")
            for answer in summary.get("lookahead", []):
                print(
                    f"  {arm}: {answer['layout']} at {answer['rate_hz']:g} Hz: best lookahead "
                    f"{answer['best_lookahead_ms']} ms ({answer['best_tracking_p95_deg']:.3g} deg), "
                    f"+-1 ms costs {answer['cost_of_1ms_error_deg']}"
                )
        return 0
    if args.command == "layouts":
        from robot_controllers.bench import layouts as sweep

        document = sweep.run_layouts(
            ff_models=args.ff or sweep.FEEDFORWARD_MODELS,
            fb_models=args.fb or sweep.FEEDBACK_MODELS,
            rungs=args.rung or sweep.SWEPT_RUNGS,
            lookaheads_s=[ms / 1e3 for ms in args.lookahead_ms] if args.lookahead_ms else sweep.LOOKAHEADS_S,
            seeds=args.seeds,
            workers=args.workers,
        )
        path = sweep.write_layouts(document)
        summary = document["summary"]["layouts"]
        print(f"wrote {path}; ctc bandwidth {summary['ctc']['bandwidth_hz']:.4g} Hz")
        for pair in summary["per_pair"]:
            pick = pair["recommendation"]
            pair_name = f"ff={pair['feedforward_model']} fb={pair['feedback_model']}"
            print(f"  {pair_name}: {pick['name']} - {pick['why']}")
        print(f"overall: {summary['overall']['name']} - {summary['overall']['why']}")
        return 0

    from robot_controllers.bench.run import boxes_with_ladders, run_box, write_results
    from robot_controllers.registry import box_by_slug

    boxes = [box_by_slug(s) for s in args.box] if args.box else boxes_with_ladders()
    for box in boxes:
        document = run_box(box, controllers=args.controller, rungs=args.rung, seeds=args.seeds,
                           workers=args.workers, trace=not args.no_trace)
        path = write_results(document)
        recommendation = document["summary"].get("recommendation") or {}
        print(f"{box.name}: wrote {path}; recommendation: {recommendation.get('controller')} - {recommendation.get('why')}")
    return 0


def _legsweep(args: argparse.Namespace) -> int:
    """`robot-controllers legsweep`: replay the real legs at each speed fraction, stream rows, write the ledger(s).
    Reads only the repo's leg file (no /archive, no /home paths) unless --export-legs."""
    import json
    import time
    from pathlib import Path

    from robot_controllers.bench import real_leg_sweep as study

    if args.export_legs:
        print(study.export_leg_file(Path(args.leg_file) if args.leg_file else study.LEG_FILE))
        return 0
    if args.workers > 2:
        print("legsweep: --workers is at most 2", file=sys.stderr)
        return 2
    leg_file = Path(args.leg_file) if args.leg_file else study.LEG_FILE
    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_dir = Path(args.out_dir) if args.out_dir else study.RESULTS_DIR
    legs, dropped, total = study.read_leg_file(leg_file)
    stages = ("middle", "full") if args.stage == "both" else (args.stage,)
    for stage in stages:
        chosen = study.middle_legs(legs) if stage == "middle" else legs
        fractions = study.MIDDLE_FRACTIONS if stage == "middle" else study.FRACTIONS
        tasks = [(leg.leg_id, f) for leg in chosen for f in fractions]
        episodes = sum(len(study.runs_for(leg)) * len(fractions) for leg in chosen)
        stream = out_dir / "runs" / run_id / f"rows.{stage}.jsonl"
        print(f"legsweep {run_id} {stage}: {len(legs)} of {total} legs in the file; {len(tasks)} groups, {episodes} "
              f"episodes -> {stream}", flush=True)
        started = time.time()
        study.run_study(tasks, stream, workers=args.workers, leg_file=leg_file)
        wall = time.time() - started
        path = out_dir / ("results.middle.json" if stage == "middle" else "results.json")
        ledger = study.build_ledger(stream, run_id=run_id, wall_s=round(wall, 1), dropped=dropped, legs=legs,
                                    total=total, extra={"workers": args.workers, "stage": stage,
                                                        "leg_file": str(leg_file.relative_to(study.REPO_ROOT))
                                                        if leg_file.is_relative_to(study.REPO_ROOT) else str(leg_file),
                                                        **study.provenance()})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ledger, separators=(",", ":")))
        print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB), {ledger['generated']['episodes']} episodes in "
              f"{wall:.0f} s; parity {ledger['summary']['g_parity']['all']}", flush=True)
    return 0


def _touch(args: argparse.Namespace) -> int:
    """`robot-controllers touch`: run the ladder, write the ledger, print the headline."""
    from pathlib import Path

    from robot_controllers.bench import touch as ladder

    if args.workers > 2:
        print("touch: --workers is at most 2 (amendment 5.10)", file=sys.stderr)
        return 2
    which = ladder.subset() if args.subset else None
    sweep = ladder.sweep_subset() if args.subset else None
    document = ladder.run_touch(which, sweep=sweep, workers=args.workers,
                               sidecar_root=None if args.no_sidecar else ladder.SIDECAR_ROOT)
    default = ladder.ledger_path()
    path = Path(args.out) if args.out else default.with_name("results.subset.json") if args.subset else default
    ladder.write_touch(document, path)
    generated = document["generated"]
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB): {generated['episodes']} touch + "
          f"{generated['sweep_episodes']} sweep episodes ({generated['diverged']} diverged, {generated['failed']} "
          f"failed) in {generated['wall_s']} s; traces {document['outputs']['traces']}")
    for controller, entry in document["summary"]["headline"].items():
        limit = entry["limiting"]
        why = "" if not limit else (f"; limited at {limit['speed_mm_s']:g} mm/s by {limit['gate']} {limit['metric']} "
                                    f"({limit['pose']}, {limit['scene']}, drive {limit['drive']})")
        speed = entry["speed_mm_s"]
        print(f"  {controller}: {'-' if speed is None else f'{speed:g} mm/s'} at {entry['stiffness_n_mm']:g} N/mm{why}")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    """`robot-controllers calibrate`: the v1 recipe (the trajectory's effort, board PD, secant_mid_ff) on the arm's
    target, on a twin whose bus is known, through `calibration.calibrate_bus` (CONTRACT §5.2)."""
    import dataclasses
    import json

    from robot_controllers.bench.arms import arm
    from robot_controllers.bench.layouts import layout_spec
    from robot_controllers.bench.rungs import bus_variant, rate_variant
    from robot_controllers.calibration import calibrate_bus, datasheet_bus
    from robot_controllers.timing import BusTiming

    spec_arm = arm(args.arm)
    targets = {t.id: t for t in spec_arm.targets()}
    target_id = args.target if "/" in args.target else f"{args.arm}/{args.target}"
    if target_id not in targets:
        print(f"no target {target_id!r}; {args.arm} has {', '.join(sorted(targets))}", file=sys.stderr)
        return 2
    rung = targets[target_id].rung()
    if args.rate is not None and args.rate != rung.timing.rate_hz:
        rung = rate_variant(rung, args.rate)
    if args.bus_ms is not None or args.jitter_ms:
        delays = rung.timing.command_delay_s if args.bus_ms is None else tuple(v / 1e3 for v in args.bus_ms)
        delays = delays[0] if isinstance(delays, tuple) and len(delays) == 1 else delays
        rung = bus_variant(rung, delays, args.jitter_ms / 1e3)
    joints = len(spec_arm.joint_names)
    if args.nominal_ms is None:
        nominal = datasheet_bus(joints)
    else:
        values = tuple(v / 1e3 for v in args.nominal_ms)
        nominal = BusTiming(values[0] if len(values) == 1 else values, source="assumed:--nominal-ms")

    def spec_at(lookahead: float | tuple[float, ...]) -> object:
        return layout_spec("trajectory", "trajectory", "board_gains", "board", lookahead_s=lookahead,
                           interpolation="secant_mid_ff", arm=args.arm)

    result = calibrate_bus(spec_at, rung, nominal=nominal, method=args.method,
                           tolerance_s=args.tolerance_ms / 1e3, seed=args.seed, friction=args.friction)
    if args.json:
        print(json.dumps(dataclasses.asdict(result), indent=2, default=str))
        return 0
    truth = rung.timing.command_delays(joints)
    print(f"{rung.id} at {rung.timing.rate_hz:g} Hz, {args.method}; nominal = {nominal.source}")
    print(f"  {'joint':<22}{'nominal':>10}{'measured':>10}{'delta':>10}{'twin bus':>10}")
    measured = result.measured.per_joint(joints)
    for j, name in enumerate(spec_arm.joint_names):
        print(f"  {name:<22}{1e3 * nominal.per_joint(joints)[j]:>8.2f}ms{1e3 * measured[j]:>8.2f}ms"
              f"{1e3 * result.delta_s[j]:>+8.2f}ms{1e3 * truth[j]:>8.2f}ms")
    for lookahead, p95 in result.curve:
        print(f"  sweep: lookahead {1e3 * lookahead:5.2f} ms -> tracking p95 {p95:.4g} deg")
    print(("WITHIN: " if result.within else "OUTSIDE: ") + result.why)
    return 0


def _grade(args: argparse.Namespace) -> int:
    """`robot-controllers grade`: the population on every scenario (CONTRACT §5.7), resumable, arm-powered aware."""
    from robot_controllers import grade
    from robot_controllers.bench.population import POPULATION

    document = grade.run_grade(
        args.arm or None,
        workers=args.workers,
        configs=tuple(args.config) if args.config else POPULATION,
        resume=not args.fresh,
        wait_for_arm=not args.no_wait,
    )
    path = grade.write_grade(document)
    generated = document["generated"]
    print(f"wrote {path}: {generated['rows']} rows, {generated['episodes']} episodes in {generated['wall_s']} s"
          + ("" if generated["complete"] else " (INCOMPLETE: rerun to resume)"))
    for arm_name, summary in document["summary"].items():
        for objective, entry in summary["headline"].items():
            if entry:
                print(f"  {arm_name} {objective}: {entry['config']} ({entry['metric']} {entry['value']:.4g}; "
                      f"within 10 %: {', '.join(entry['within_10pct'])}) on {entry['scenario']}")
    if args.requests:
        from robot_controllers.real.requests import write_requests

        for request in write_requests(ledger=document):
            print(f"  wrote {request}")
    return 0 if generated["complete"] else 3


def _recommend(args: argparse.Namespace) -> int:
    """`robot-controllers recommend`: look the best config up for a setup (CONTRACT §5.7)."""
    import json

    from robot_controllers.bench.scenarios import IDEAL_DELAY_S, RIG_DEVICES, RIG_EXCHANGE_S, RIG_SOURCE
    from robot_controllers.models import DriverCaps
    from robot_controllers.recommend import Setup, recommend
    from robot_controllers.timing import BusTiming

    count = args.joints
    if count is None:
        try:
            from robot_controllers.bench.arms import arm

            count = len(arm(args.arm).joint_names)
        except KeyError:
            print(f"{args.arm!r} is not a registered arm: pass --joints", file=sys.stderr)
            return 2
    if args.bus_ms:
        values = tuple(v / 1e3 for v in args.bus_ms)
        bus = BusTiming(values[0] if len(values) == 1 else values, source="assumed:--bus-ms")
    elif args.bus == "rig":
        bus = BusTiming.from_datasheet(RIG_EXCHANGE_S, RIG_DEVICES, slot_order=tuple(range(count)), source=RIG_SOURCE)
    elif args.bus == "ideal":
        bus = BusTiming(IDEAL_DELAY_S, source="twin:ideal")
    else:
        from robot_controllers.calibration import datasheet_bus

        bus = datasheet_bus(count)
    if args.jitter_ms:
        import dataclasses

        bus = dataclasses.replace(bus, jitter_s=args.jitter_ms / 1e3)
    caps = DriverCaps(board_pd=not args.no_board_pd, per_tick_gains=not args.no_per_tick_gains,
                      feedforward_field=not args.no_ff_field, max_rate_hz=args.max_rate)
    setup = Setup(args.arm, args.rate, bus, args.ff, args.ff_error, caps, args.gains, args.speed, args.joints)
    answer = recommend(setup, objective=args.objective)
    if args.json:
        print(json.dumps({
            "config": answer.config,
            "controller": None if answer.controller is None else answer.controller.name,
            "runner_up": answer.runner_up,
            "scenario": answer.scenario,
            "arm": answer.arm,
            "why": answer.why,
            "expected": answer.expected,
            "evidence": answer.evidence,
        }, indent=1))
        return 0
    if answer.controller is None:
        print(f"no recommendation: {answer.why}")
        return 1
    print(f"{answer.config}: {answer.controller.name}")
    print(f"  {answer.why}")
    for name in ("tool_p95_mm", "tracking_p95_deg", "collision_detect_ms", "collision_peak_nm", "collision_margin",
                 "host_duty_pct", "wire_bytes_per_s"):
        value = answer.expected.get(name)
        if value is not None:
            print(f"  expected {name}: {value:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def _a_to_b(args: argparse.Namespace) -> int:
    """Run the pendulum A-to-B rung (CONTRACT amendment 16) and write its ledger; exit 1 when the summary is red."""
    import json

    from robot_controllers.bench import a_to_b
    from robot_controllers.bench.calibration_record import calibrated_params, twin_calibration_record

    record = twin_calibration_record()
    path = a_to_b.write_a_to_b_ledger(calibrated_params(record), record.to_dict(), args.out)
    document = json.loads(path.read_text())
    for row in document["a_to_b"]["rows"]:
        verdict = ("caught" if not row["passed"] else "NOT CAUGHT") if row["mutant"] else ("pass" if row["passed"] else "fail")
        metrics = row["metrics"]
        print(f"{row['variant']:<11} {row['speed_fraction']:>4.0%}  {verdict:<10} tracking p95 "
              f"{metrics['tracking_p95_deg']:.3f}°  settle {metrics['settle_error_deg']:.3f}°  "
              f"peak {metrics['peak_torque_nm']:.2f} N·m")
    print(f"wrote {path}")
    return 0 if all(value for key, value in document["summary"].items() if isinstance(value, bool)) else 1


def _bringup(args: argparse.Namespace) -> int:
    """Run the pendulum bring-up checks (CONTRACT amendment 15) and write their ledger; exit 1 when one fails."""
    import json

    from robot_controllers.bench import bringup

    path = bringup.write_bringup_ledger(args.out)
    document = json.loads(path.read_text())
    for row in document["hold"]["rows"]:
        errors = ", ".join(f"{hold['angle_deg']:g}°: {hold['hold_error_deg']:.3f}°" for hold in row["holds"])
        verdict = ("caught" if not row["passed"] else "NOT CAUGHT") if row["mutant"] else ("pass" if row["passed"] else "FAIL")
        print(f"hold  {row['variant']:<12} {verdict:<10} {errors}")
    for row in document.get("gravity_compensation", {}).get("rows", []):
        verdict = ("caught" if not row["passed"] else "NOT CAUGHT") if row.get("mutant") else ("pass" if row["passed"] else "FAIL")
        print(f"guide {row['case']:<20} {verdict:<10} drift {row['metrics']['hold_drift_deg']:.4f}°")
    print(f"wrote {path}")
    summary = document["summary"]
    return 0 if all(value for key, value in summary.items() if isinstance(value, bool)) else 1

