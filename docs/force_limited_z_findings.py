"""The words of the force-limited Z report, written after reading the full ledger (765 rows). Every number is read
from the ledger here (`L.worst`, `L.metric`, the headline); the sentences around them are the reading."""

from __future__ import annotations

from typing import Any

RB, RBC, CR, DE = "rigid_body", "rigid_body_coulomb", "cruise", "decel"
POSES = ("R1", "R2", "R3")
DRIVES = ("j1", "j2", "c1", "w1", "w2", "w3")


def findings(L: Any, n: dict[str, Any], fmt: Any) -> dict[str, str]:
    H = L.doc["summary"]["headline"]

    def safe(variant: str) -> str:
        speed = H[variant]["speed_mm_s"]
        return "none" if speed is None else f"{speed:g} mm/s"

    def per_pose(name: str, c: str, ff: str, profile: str, scene: str, speed: float, reaction: str, digits: int = 3,
                 unit: str = "") -> str:
        return " / ".join(fmt(L.metric(name, c, ff, profile, scene, speed, p, reaction), digits) for p in POSES) + (
            f" {unit}" if unit else "")

    def w(name: str, c: str, speed: float, reaction: str = "watch_lift", scene: str = "item_early", ff: str = RB,
          profile: str = CR, digits: int = 3) -> str:
        return fmt(L.worst(name, c, ff, profile, scene, speed, reaction), digits)

    bind = L.doc["definition"]["torque_limit"]["static_bind_force_n"]

    def weakest(pose: str, force: str) -> str:
        values = {k: v for k, v in bind[pose][force].items() if v is not None}
        drive = min(values, key=values.get)
        return f"{values[drive]:.1f} N ({drive})"

    big = {d: max(r["metrics"][f"gear_load_ratio.{d}"] for r in L.rows) for d in ("j1", "j2", "c1")}
    big_drive = max(big, key=big.get)

    lead = (
        "Of the new ideas, only the host-side position slip at 5 N raises the safe touch speed, from 50 to "
        f"{safe('position_slip_z_5|rigid_body|cruise')} (the same as round 2's soft Z x0.7), and friction feed-forward "
        "removes soft Z's stop-short; nothing here makes 200 mm/s safe, because a wrist gearbox (w1 or w2) still "
        "passes its rating in the 50-100 ms between hitting a too-tall item and the watch's stop. The next thing to "
        "try is the position slip with the bus delay and lookahead allowed for, so it cannot clip in free air."
    )

    a = (
        "<p><b>At 100 mm/s, yes; at 200 mm/s, no.</b> Item 20 mm early, real watch, worst of R1-R3: today's gains press "
        f"{w('press_peak_n', 'stiff_today', 100)} N and load a gear to {w('gear_load_ratio_max', 'stiff_today', 100)} of its "
        f"rating (G3 fails by a hair); the board torque limit gives {w('press_peak_n', 'torque_limit_z_5', 100)} N / "
        f"{w('gear_load_ratio_max', 'torque_limit_z_5', 100)} (5 N) and {w('press_peak_n', 'torque_limit_z_10', 100)} N / "
        f"{w('gear_load_ratio_max', 'torque_limit_z_10', 100)} (10 N); the position slip "
        f"{w('press_peak_n', 'position_slip_z_5', 100)} N / {w('gear_load_ratio_max', 'position_slip_z_5', 100)} (5 N) and "
        f"{w('press_peak_n', 'position_slip_z_10', 100)} N / {w('gear_load_ratio_max', 'position_slip_z_10', 100)} (10 N). "
        "At 200 mm/s every limited controller still takes a gear past its rating: torque limit "
        f"{w('gear_load_ratio_max', 'torque_limit_z_5', 200)} (5 N) / {w('gear_load_ratio_max', 'torque_limit_z_10', 200)} "
        f"(10 N), position slip 10 N {w('gear_load_ratio_max', 'position_slip_z_10', 200)} (today "
        f"{w('gear_load_ratio_max', 'stiff_today', 200)}); the 5 N slip never touched at R2 (below). Today's peak comes "
        "about 50 ms after the hit, while the press is still building and before the watch's stop; neither limiter "
        "acts in time (the slip moves the target once per 20 ms host tick and waits for the measured gap).</p>"
        "<p><b>The position slip is the better mechanism.</b> Without the watch (reaction none; the settled press "
        "0.3-0.5 s after the hit, R1 / R2 / R3, 100 mm/s) it holds "
        f"{per_pose('press_settled_n', 'position_slip_z_5', RB, CR, 'item_early', 100.0, 'none', 2, 'N')} at 5 N and "
        f"{per_pose('press_settled_n', 'position_slip_z_10', RB, CR, 'item_early', 100.0, 'none', 2, 'N')} at 10 N (today "
        f"{per_pose('press_settled_n', 'stiff_today', RB, CR, 'item_early', 100.0, 'none', 2, 'N')}), with no drive pinned "
        f"at a cap, and it is the only new controller that lifts the headline (to {safe('position_slip_z_5|rigid_body|cruise')}). "
        f"The board torque limit settles at {per_pose('press_settled_n', 'torque_limit_z_5', RB, CR, 'item_early', 100.0, 'none', 2, 'N')} "
        "(5 N): nothing at R1, because a board cap is symmetric about zero while a downward press first <i>unloads</i> "
        "the gravity-loaded drives. The static press at which the cap binds (weakest drive) is "
        f"{weakest('R1', '5')} at R1, {weakest('R2', '5')} at R2, {weakest('R3', '5')} at R3 for F_max = 5 N (recorded "
        "before the run). Meanwhile the wrist drives w2 and w3, whose caps shrink to |feed-forward| + friction "
        "(≈0.1-0.4 N·m), sit at their cap for over a second without the watch (cap hold up to "
        f"{w('cap_hold_max_s', 'torque_limit_z_5', 100, 'none')} s at 5 N, {w('cap_hold_max_s', 'torque_limit_z_10', 100, 'none')} s "
        f"at 10 N) and the gear load rises above today's ({w('gear_load_ratio_max', 'torque_limit_z_10', 100, 'none')} vs "
        f"{w('gear_load_ratio_max', 'stiff_today', 100, 'none')} at 100 mm/s, 10 N); when the watch's back-out restores "
        "the deployed caps the pinned wrist snaps back (a 1.26 × rated w2 spike 17 ms after the stop at 200 mm/s, R2, "
        "measured by re-running that episode).</p>"
        "<p><b>What the position slip costs.</b> e_max = F_max / K_z is only "
        + ", ".join(f"{L.doc['definition']['poses_detail'][p]['e_max_mm']['5']:.1f} mm ({p})" for p in POSES)
        + " at 5 N, and in free flight at 200 mm/s the gap the host sees (its reading is ~7 ms old, its command 5-13 ms "
        "ahead) exceeds that: at R2 it clipped in free air, latched, and rested "
        f"{fmt(L.metric('reach_error_mm', 'position_slip_z_5', RB, CR, 'free', 200.0, 'R2', 'none'), 3)} mm above the plan; on "
        f"the belt the tip stopped {fmt(L.metric('belt_gap_mm', 'position_slip_z_5', RB, CR, 'belt', 200.0, 'R2', 'watch_lift'), 3)} "
        "mm short and never touched. It also chatters more (torque-rate RMS on the item at 100 mm/s "
        f"{w('torque_rate_rms_nm_s', 'position_slip_z_5', 100)} N·m/s vs today's {w('torque_rate_rms_nm_s', 'stiff_today', 100)}), "
        "and once latched with the press under the watch's margins the watch never trips, so the arm keeps resting on "
        "the item until something else lifts it.</p>"
    )

    b = (
        f"<p>Limp Z softens the first hit (item, 100 mm/s, R1 / R2 / R3: "
        f"{per_pose('first_hit_peak_n', 'limp_z', RB, CR, 'item_early', 100.0, 'watch_lift', 3, 'N')} vs today's "
        f"{per_pose('first_hit_peak_n', 'stiff_today', RB, CR, 'item_early', 100.0, 'watch_lift', 3, 'N')}) and almost "
        f"removes the press (peak {per_pose('press_peak_n', 'limp_z', RB, CR, 'item_early', 100.0, 'watch_lift', 3, 'N')}; "
        f"settled without the watch {per_pose('press_settled_n', 'limp_z', RB, CR, 'item_early', 100.0, 'none', 2, 'N')}). "
        "But with no stiffness the arm cannot reach: in free air it rests "
        f"{per_pose('reach_error_mm', 'limp_z', RB, CR, 'free', 100.0, 'none', 3, 'mm')} above the plan at 100 mm/s (today "
        f"{per_pose('reach_error_mm', 'stiff_today', RB, CR, 'free', 100.0, 'none', 3, 'mm')}), and a planned belt touch "
        f"never reaches the belt at 50 or 100 mm/s (gap {per_pose('belt_gap_mm', 'limp_z', RB, CR, 'belt', 100.0, 'watch_lift', 3, 'mm')} "
        "at 100). Its headline is none (G1b at 50 mm/s). The first hit is mostly set by the speed and the mass behind "
        "the tip; limp Z lowers it partly because the arm sags behind its reference and arrives slower.</p>"
    )

    c = (
        "<p><b>Yes: friction feed-forward removes the stop-short.</b> Free air, rests above the plan, R1 / R2 / R3 at 100 "
        f"mm/s: soft Z x0.5 {per_pose('reach_error_mm', 'soft_z_05', RB, CR, 'free', 100.0, 'none', 2)} → "
        f"{per_pose('reach_error_mm', 'soft_z_05', RBC, CR, 'free', 100.0, 'none', 2, 'mm')}; soft Z x0.7 "
        f"{per_pose('reach_error_mm', 'soft_z_07', RB, CR, 'free', 100.0, 'none', 2)} → "
        f"{per_pose('reach_error_mm', 'soft_z_07', RBC, CR, 'free', 100.0, 'none', 2, 'mm')}; today's gains "
        f"{per_pose('reach_error_mm', 'stiff_today', RB, CR, 'free', 100.0, 'none', 2)} → "
        f"{per_pose('reach_error_mm', 'stiff_today', RBC, CR, 'free', 100.0, 'none', 2, 'mm')}. Soft Z x0.5 goes from no "
        f"safe speed to {safe('soft_z_05|rigid_body_coulomb|cruise')}.</p>"
        "<p><b>The cost is a harder press after the touch:</b> the friction term keeps pushing along the reference, which "
        "still runs down into the surface, so the claw presses harder. Settled belt press at 100 mm/s, R1 / R2 / R3, "
        f"today {per_pose('press_settled_n', 'stiff_today', RB, CR, 'belt', 100.0, 'none', 2)} → "
        f"{per_pose('press_settled_n', 'stiff_today', RBC, CR, 'belt', 100.0, 'none', 2, 'N')}; worst belt gear load "
        f"{w('gear_load_ratio_max', 'stiff_today', 100, scene='belt')} → "
        f"{w('gear_load_ratio_max', 'stiff_today', 100, scene='belt', ff=RBC)} (today) and "
        f"{w('gear_load_ratio_max', 'soft_z_07', 100, scene='belt')} → {w('gear_load_ratio_max', 'soft_z_07', 100, scene='belt', ff=RBC)} "
        f"(soft Z x0.7, whose headline drops from {safe('soft_z_07|rigid_body|cruise')} to "
        f"{safe('soft_z_07|rigid_body_coulomb|cruise')}). Net: soft Z x0.5 with friction FF and soft Z x0.7 without it "
        "both reach 100 mm/s; friction feed-forward buys reach and gives back press.</p>"
    )

    d = (
        "<p><b>Decelerating into the surface does not help as defined.</b> It comes to rest exactly on the planned "
        "surface (no aim below) and the arm rests a few mm above any planned end, so a planned belt touch never "
        f"touches: tip-to-belt gap {per_pose('belt_gap_mm', 'stiff_today', RB, DE, 'belt', 100.0, 'watch_lift', 3, 'mm')} "
        "(R1 / R2 / R3, 100 mm/s); every decelerating variant fails G2b at 50 mm/s (headline none). On the too-tall item "
        "the hit comes only 5 mm into the 25 mm slow-down, so the first hit barely drops (100 mm/s, worst pose: "
        f"{w('first_hit_peak_n', 'stiff_today', 100)} → {w('first_hit_peak_n', 'stiff_today', 100, profile=DE)} N) but the "
        f"gear load does (worst {w('gear_load_ratio_max', 'stiff_today', 100)} → "
        f"{w('gear_load_ratio_max', 'stiff_today', 100, profile=DE)} at 100 mm/s; at 200 mm/s "
        f"{w('gear_load_ratio_max', 'stiff_today', 200)} → {w('gear_load_ratio_max', 'stiff_today', 200, profile=DE)}, still "
        "over). The motion is much quieter (belt torque-rate RMS at 100 mm/s "
        f"{w('torque_rate_rms_nm_s', 'stiff_today', 100, scene='belt')} → "
        f"{w('torque_rate_rms_nm_s', 'stiff_today', 100, scene='belt', profile=DE)} N·m/s, mostly because nothing is "
        "touched). Worth a retry as \"decelerate and still aim below\", which this study did not run.</p>"
    )

    e = (
        "<p>Always a wrist gearbox (rated 1.05 N·m): <b>w2</b> at pose R2 and <b>w1</b> at R1 and R3, on every "
        f"controller. The big drives (rated 18 N·m) never limit: their worst load in any row is {big_drive} at "
        f"{big[big_drive]:.2f} of rating. The first failing check at the next speed names the same drives: G2 (belt "
        "gear load > 0.6) on w2 at R2 or w1 at R3 for today's gains, both torque limits and the 10 N slip; G3 (item "
        "gear load > 1) on w2 or w1 at 200 mm/s for soft Z; G1b or G2b (reach) for limp Z, the decelerating variants "
        "and the 5 N slip at 200 mm/s. The table at the end gives the worst drive per controller and speed.</p>"
    )

    notes = (
        "<ul><li>Sim only (five-bar twin; belt 20 N/mm; seed 0; the frozen round-2 host, bus, lookahead layout and "
        "real watch with its 30 mm lift). Today's gains with rigid-body FF reproduce round 2's jtc_deployed rows "
        "exactly (the 5 shared middle-rung rows, and a test).</li>"
        "<li>The time series are 500 Hz and can miss a spike shorter than 2 ms; every gated number is from the 4 kHz "
        "plant samples in the ledger, so a figure's peak can sit below the table's.</li>"
        "<li>G3's gear load is the maximum over the whole episode, including the back-out: the torque limit's 1.26 at "
        "200 mm/s R2 comes 17 ms after the stop, when the plain back-out clears the lowered caps.</li>"
        "<li>'Commanded tip height' is the tip at the host's last command (from its latch time); the board integrates "
        "the commanded velocity between commands, which it does not show.</li>"
        "<li>Not run: a slip that allows for the bus delay and lookahead; decelerating while still aiming below; the "
        "2.7 N/mm belt; poses other than R1-R3.</li></ul>"
    )
    return {"lead": lead, "a": a, "b": b, "c": c, "d": d, "e": e, "notes": notes}
