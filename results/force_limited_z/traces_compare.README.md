# traces_compare.npz

Time series of the force-limited Z exploration (docs/force_limited_z.md), for the viewer
(`docs/touch_traces_to_rerun.py` → one Rerun `.rrd`) and the report (`docs/build_force_limited_z_report.py`).
Built by `python -m robot_controllers.bench.touch_explore traces --out <run folder>` from the run's per-episode traces.

**Which runs:** scenes belt and item_early (belt 20 N/mm), touch speeds 100 and 200 mm/s, poses R1 and R2, reactions
`none` and `watch_lift`, feed-forward `rigid_body`, approach `cruise`, all 8 controllers, plus `soft_z_07` and
`torque_limit_z_10` with `rigid_body_coulomb`: 16 cases × 10 = 160 traces (axis 0 = trace, `episodes()` order).

**Window and rate:** 0.3 s before to 0.9 s after the *planned* contact (when the reference reaches the belt, or the
item's top 20 mm higher), sampled at **500 Hz** (`rate_hz`; 1 kHz did not fit in 4 MB: 12.5 MB measured), 601 samples
(axis 1). Each sample is the 4 kHz plant sample at or just after the grid time. Float arrays are float32 rounded to
13 mantissa bits (`mantissa_bits`, ~4 significant digits, as the frozen study's traces).

| name | shape | unit | meaning |
|---|---|---|---|
| `time_ms` | (160, 601) | ms | time from the planned contact (0 = planned) |
| `force_n` | (160, 601) | N | contact force on the arm, magnitude |
| `force_z_n` | (160, 601) | N | contact force on the arm, vertical component (up +) |
| `tip_height_mm` | (160, 601) | mm | claw tip (lowest point of the tip sphere) above the planned surface, true joints |
| `cmd_tip_height_mm` | (160, 601) | mm | the same at the commanded joints the boards were running (each host command from its latch time = sent + 5.5 ms; after the position-slip filter) |
| `cmd_torque_nm` | (160, 601, 6) | N·m | commanded torque at the output: feed-forward + the board's PD, as the board applied it after its torque cap (`tau`) |
| `ff_torque_nm` | (160, 601, 6) | N·m | the feed-forward torque the board was adding |
| `felt_torque_nm` | (160, 601, 6) | N·m | felt torque at the gearbox = gear torque τ_motor − rotor inertia·q̈ (signed) |
| `gear_load` | (160, 601, 6) | × rated | \|felt\| / the gearbox's rated torque (`rated_nm`) |
| `at_cap` | (160, 601, 6) | bool | the board was at its torque cap |
| `pos_err_deg` | (160, 601, 6) | degrees | commanded − true joint position |
| `worst_gear_load` | (160,) | × rated | max of `gear_load` over the window and the six drives |
| `worst_drive` | (160,) | str | the drive giving it |
| `key` | (160,) | str | the ledger row key (`results/force_limited_z/results.json`) |
| `controller`, `ff`, `profile`, `scene`, `pose`, `reaction` | (160,) | str | the episode's fields |
| `speed_mm_s` | (160,) | mm/s | touch speed |
| `display_name` | (160,) | str | the controller's display name (+ " + friction FF") |
| `drives` | (6,) | str | j1, j2, c1, w1, w2, w3 (axis 2) |
| `rated_nm` | (6,) | N·m | rated gear torque per drive (18, 18, 18, 1.05, 1.05, 1.05) |
| `rate_hz`, `mantissa_bits` | () | | 500, 13 |

```
cd ~/robot_controllers && uv run --frozen --with rerun-sdk python docs/touch_traces_to_rerun.py
```
