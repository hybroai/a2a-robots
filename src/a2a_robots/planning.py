"""The planning layer between a skill and joint-level control.

A planner turns a pose target (or waypoint path) into a joint trajectory: one
position target per control step for the joints that carry the hand (a floating
base in simulation, an arm on a real robot). The backend streams those targets
to the robot and checks the stop flag between them. Collision checking belongs
to the planner or controller, because only it knows the scene.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from .skills import FailureCode, Pose


class PathCheck(StrEnum):
    """What level of swept-path validation a planner or backend performs before moving."""

    NONE = "none"
    # Joint limits and intermediate end-effector FK poses are verified inside
    # workspace/zones; elbow and upper-arm link collisions are NOT checked.
    EE_WORKSPACE = "ee_workspace"
    # Full swept path is collision-checked against robot and scene/cell geometry.
    COLLISION = "collision"

    def satisfies(self, required: PathCheck) -> bool:
        return _PATH_CHECK_RANK[self] >= _PATH_CHECK_RANK[required]


_PATH_CHECK_RANK: dict[PathCheck, int] = {
    PathCheck.NONE: 0,
    PathCheck.EE_WORKSPACE: 1,
    PathCheck.COLLISION: 2,
}


@dataclass(frozen=True, slots=True)
class JointTrajectory:
    """Position targets for ``joints``, one per control step of ``dt`` seconds.

    The last point is the goal.
    """

    joints: tuple[str, ...]
    points: tuple[tuple[float, ...], ...]
    dt: float


class PlanError(Exception):
    """No safe trajectory exists. Becomes a completed skill with ``success: false``."""

    def __init__(self, failure_code: FailureCode, detail: str) -> None:
        super().__init__(detail)
        self.failure_code = failure_code
        self.detail = detail


class Planner(ABC):
    @property
    def path_check(self) -> PathCheck:
        """Path validation guarantee this planner provides."""
        return PathCheck.NONE

    @abstractmethod
    def plan(
        self, hand: str, start: Mapping[str, float], target: Pose, dt: float
    ) -> JointTrajectory:
        """Plan from the joint positions ``start`` to a configuration that puts
        ``hand`` at ``target``. Raise ``PlanError`` when there is none."""

    def plan_path(
        self,
        hand: str,
        start: Mapping[str, float],
        waypoints: Sequence[Pose],
        dt: float,
        *,
        blend_radius_m: float = 0.0,
        speed_scale: float = 1.0,
    ) -> JointTrajectory:
        """Plan one continuous trajectory through ``waypoints``.

        Override in planners that support ``move_path``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support plan_path")


def interpolate(
    start: Sequence[float], goal: Sequence[float], max_speeds: Sequence[float], dt: float
) -> list[tuple[float, ...]]:
    """Points from ``start`` (excluded) to ``goal`` (included), one per ``dt``.

    Uses a smooth (minimum-jerk) time scaling that starts and ends at rest; the
    duration is chosen so no joint exceeds its entry in ``max_speeds``.
    """
    # Minimum-jerk peak speed is 1.875 times the average speed.
    duration = max(
        (1.875 * abs(b - a) / v for a, b, v in zip(start, goal, max_speeds, strict=True)),
        default=0.0,
    )
    steps = max(1, math.ceil(duration / dt - 1e-9))
    points = []
    for i in range(1, steps + 1):
        s = i / steps
        blend = s**3 * (10 - 15 * s + 6 * s**2)
        points.append(tuple(a + (b - a) * blend for a, b in zip(start, goal, strict=True)))
    return points


def sample_joint_progress_indices(
    start: Sequence[float],
    points: Sequence[Sequence[float]],
    *,
    max_samples: int,
    step_rad: float = 0.2,
) -> list[int]:
    """Select bounded trajectory indices spaced evenly in joint progress, ending at the goal.

    Because ``interpolate`` uses a minimum-jerk S-curve that bunches points near
    the start and end, matching uniform fractions of dominant-joint progress
    keeps spacing even across joint space while capping evaluations to at most
    ``max_samples`` checkpoints (always including the final goal point).
    """
    if max_samples < 1:
        raise ValueError("max_samples must be at least 1")
    if step_rad <= 0.0:
        raise ValueError("step_rad must be positive")
    count = len(points)
    if count <= 1:
        return list(range(count))
    goal = points[-1]
    max_delta = max((abs(b - a) for a, b in zip(start, goal, strict=True)), default=0.0)
    desired = min(max_samples, max(2, math.ceil(max_delta / step_rad))) if max_delta > 0.0 else 1
    if count <= desired:
        return list(range(count))
    targets = [k / desired for k in range(1, desired)]
    if not targets:
        return [count - 1]
    dom = max(range(len(start)), key=lambda i: abs(goal[i] - start[i]))
    span = goal[dom] - start[dom]
    indices: list[int] = []
    cursor = 0
    for frac in targets:
        if cursor >= count - 1:
            break
        best_idx = cursor
        best_err = math.inf
        for idx in range(cursor, count - 1):
            progress = (points[idx][dom] - start[dom]) / span
            err = abs(progress - frac)
            if err < best_err:
                best_err = err
                best_idx = idx
            elif progress > frac:
                break
        if not indices or best_idx != indices[-1]:
            indices.append(best_idx)
        cursor = best_idx + 1
    if not indices or indices[-1] != count - 1:
        indices.append(count - 1)
    return indices
