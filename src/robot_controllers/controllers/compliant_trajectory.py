"""The compliant trajectory controller: the JTC's law, plus the trajectory's planned stiffness, damping and torque
cap in every command (CONTRACT amendment 9, §9.2).

    from robot_controllers.controllers.compliant_trajectory import CompliantTrajectoryController
    controller = CompliantTrajectoryController(CompliantJointTrajectory(trajectory=..., stiffness=...), config)
    command, _ = controller.tick(state, dt)     # the JTC's command on nominal(), with the columns sampled where it samples

Zach, 2026-12-02: "Concretely I think this is just about having another controller we can use beside the JTC. And
then we can have JointTrajectory Type that aloows for these stiffness information to be added. That bigger type of
message we can always reduce to the normal joint trajectory one."

- **The law is `JointTrajectoryController`'s, exactly**: this class is one, run on each message's `nominal()` (the
  same clock, sampler, end hold, path-tolerance abort, `replace_input`, `submit` and its checks, blend, status and
  events). A plain `JointTrajectory`, or `CompliantJointTrajectory.plain(...)`, gets the JTC's commands field for
  field.
- **The columns**: each tick, at the time `s` the JTC samples the active trajectory (its own clock, the end held),
  `stiffness` and `damping` = `gains_at(s, extrapolate="clamp")`, None for a column the trajectory does not carry
  (the board's configured gains), NaN cells passed through (that board's default). `max_effort` per joint is the
  column's value where the config has no cap, the config's cap where the cell is NaN, and the smaller of the two
  otherwise. WHY the smaller: the config's cap is the deployment's safety cap; a trajectory may lower it, never
  raise it.
- **Not faded**: a blended submit fades position, velocity and feed-forward as amendment 8.5 says, but the columns
  are the newest active trajectory's from its switch tick on. WHY: the type does not know a board's default, so a
  NaN cell cannot be mixed; softening is always safe, and a planned ramp is the trajectory's job.
- After the end the last sample's columns are held with the position; a path-tolerance abort latches the columns
  sampled on the abort tick with the hold.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import CompliantJointTrajectory, JointTrajectory

from robot_controllers.controllers.joint_trajectory import (
    JointTrajectoryConfig,
    JointTrajectoryController,
    _Pending,
)


def _nominal(message: Any) -> Any:
    """The plain path the JTC's law runs on; anything that is not a compliant trajectory is passed on as it is
    (so the JTC's own refusals answer it)."""
    return message.nominal() if isinstance(message, CompliantJointTrajectory) else message


class CompliantTrajectoryController(JointTrajectoryController):
    """`JointTrajectoryController` on `message.nominal()`, with the active trajectory's stiffness, damping and
    max_effort columns in every command (see the module docstring). `message` is a `CompliantJointTrajectory` or a
    plain `JointTrajectory`; `config` the JTC's own `JointTrajectoryConfig` (no new field)."""

    def __init__(
        self,
        message: CompliantJointTrajectory | JointTrajectory,
        config: JointTrajectoryConfig | None = None,
    ) -> None:
        self._columns: CompliantJointTrajectory | None = None
        self._latched: tuple[ServoCommand, ServoCommand] | None = None  # (the JTC's hold, it with the columns)
        super().__init__(message, config)

    # --- the law: the JTC's, on nominal() ------------------------------------------------------------------

    def _load(self, message: CompliantJointTrajectory | JointTrajectory) -> None:
        super()._load(_nominal(message))  # raises before anything is assigned when the path cannot run
        compliant = isinstance(message, CompliantJointTrajectory)
        has_columns = compliant and any(
            getattr(message, name) is not None for name in ("stiffness", "damping", "max_effort")
        )
        # WHY None for a plain one: then the command is the JTC's object, field for field (the parity gate)
        self._columns = message if has_columns else None
        self._latched = None

    def _check_submit(
        self, trajectory: Any, at_s: float | None, name: str, measured: JointState | None
    ) -> _Pending | tuple[str, str]:
        # a compliant trajectory is checked as its nominal() is; the pending slot keeps the whole message, so the
        # switch (`_load`) takes its columns too
        checked = super()._check_submit(_nominal(trajectory), at_s, name, measured)
        if isinstance(checked, _Pending) and isinstance(trajectory, CompliantJointTrajectory):
            return dataclasses.replace(checked, trajectory=trajectory)
        return checked

    def tick(self, state: JointState, dt: float) -> tuple[ServoCommand, dict[str, float]]:
        command, extras = super().tick(state, dt)
        if self._columns is None:
            return command, extras
        if self._hold is not None:
            # the hold after an abort is latched: the columns of the abort tick go with it, once
            if self._latched is None or self._latched[0] is not self._hold:
                self._latched = (self._hold, self._with_columns(command, self.clock_s))
            return self._latched[1], extras
        return self._with_columns(command, self.clock_s), extras

    # --- the columns ---------------------------------------------------------------------------------------

    def _with_columns(self, command: ServoCommand, time: float) -> ServoCommand:
        stiffness, damping, column_cap = self._columns.gains_at(time, extrapolate="clamp")
        max_effort = command.max_effort  # the JTC's: the config's cap, or None
        if column_cap is not None:
            if max_effort is None:
                max_effort = column_cap
            else:
                config_cap = np.asarray(max_effort, dtype=float)
                max_effort = np.where(
                    np.isnan(column_cap), config_cap, np.where(np.isnan(config_cap), column_cap,
                                                               np.minimum(column_cap, config_cap))
                )
        return command.replace(stiffness=stiffness, damping=damping, max_effort=max_effort)
