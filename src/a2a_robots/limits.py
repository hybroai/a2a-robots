"""Safety limits checked before anything moves.

Physical safety bounds (workspace box, keep-out zones, safety planes, speed
ceilings) may come from a robot controller via ``ControllerLimits`` or from the
adapter via ``SafetyLimits``. Adapter execution limits (step caps, path budget,
timeouts) live on ``SafetyLimits``. Full swept path collision checking is the
planner/controller's job and is enforced by ``RobotController`` via ``PathCheck``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from .skills import FailureCode, Pose

LimitsSource = Literal["adapter", "controller", "merged"]


def _check_positive(name: str, value: float | None) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number")


def _check_box(
    name: str,
    min_xyz: tuple[float, float, float],
    max_xyz: tuple[float, float, float],
) -> None:
    if len(min_xyz) != 3 or len(max_xyz) != 3:
        raise ValueError(f"{name} min_xyz and max_xyz must have 3 coordinates")
    for lo, hi in zip(min_xyz, max_xyz, strict=True):
        if (
            isinstance(lo, bool)
            or isinstance(hi, bool)
            or not math.isfinite(lo)
            or not math.isfinite(hi)
            or lo > hi
        ):
            raise ValueError(f"{name} bounds must be finite with min_xyz <= max_xyz")


@dataclass(frozen=True, slots=True)
class Workspace:
    """Axis-aligned box, in metres, in ``frame``."""

    frame: str
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]

    def __post_init__(self) -> None:
        if not isinstance(self.frame, str) or not self.frame:
            raise ValueError("workspace.frame must be a non-empty string")
        _check_box("workspace", self.min_xyz, self.max_xyz)

    def contains(self, position: tuple[float, float, float]) -> bool:
        return all(
            lo <= v <= hi for v, lo, hi in zip(position, self.min_xyz, self.max_xyz, strict=True)
        )

    def contains_workspace(self, other: Workspace) -> bool:
        """True when ``other`` is in the same frame and lies entirely inside ``self``."""
        if other.frame != self.frame:
            return False
        return all(
            lo <= o_lo and o_hi <= hi
            for lo, hi, o_lo, o_hi in zip(
                self.min_xyz, self.max_xyz, other.min_xyz, other.max_xyz, strict=True
            )
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "min_xyz": [float(v) for v in self.min_xyz],
            "max_xyz": [float(v) for v in self.max_xyz],
        }


@dataclass(frozen=True, slots=True)
class SafetyPlane:
    """Half-space in ``workspace.frame``: ``dot(normal, position) <= offset_m`` is allowed."""

    name: str
    normal: tuple[float, float, float]
    offset_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("safety plane name must be a non-empty string")
        if len(self.normal) != 3 or any(
            isinstance(v, bool) or not math.isfinite(v) for v in self.normal
        ):
            raise ValueError("safety plane normal must be 3 finite numbers")
        norm = math.sqrt(sum(v * v for v in self.normal))
        if abs(norm - 1.0) > 1e-3:
            raise ValueError("safety plane normal must be a unit vector")
        if isinstance(self.offset_m, bool) or not math.isfinite(self.offset_m):
            raise ValueError("safety plane offset_m must be finite")

    def allows(self, position: tuple[float, float, float]) -> bool:
        dot = sum(n * p for n, p in zip(self.normal, position, strict=True))
        return dot <= self.offset_m + 1e-9

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "normal": [float(v) for v in self.normal],
            "offset_m": float(self.offset_m),
        }


@dataclass(frozen=True, slots=True)
class BoxZone:
    """Axis-aligned box in ``workspace.frame`` (keep-out when ``max_speed_m_s`` is None)."""

    name: str
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]
    max_speed_m_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("box zone name must be a non-empty string")
        _check_box(f"box zone {self.name!r}", self.min_xyz, self.max_xyz)
        _check_positive(f"box zone {self.name!r} max_speed_m_s", self.max_speed_m_s)

    def contains(self, position: tuple[float, float, float]) -> bool:
        return all(
            lo <= v <= hi for v, lo, hi in zip(position, self.min_xyz, self.max_xyz, strict=True)
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "min_xyz": [float(v) for v in self.min_xyz],
            "max_xyz": [float(v) for v in self.max_xyz],
        }
        if self.max_speed_m_s is not None:
            data["max_speed_m_s"] = float(self.max_speed_m_s)
        return data


@dataclass(frozen=True, slots=True)
class ControllerLimits:
    """Physical safety envelope read directly from a robot controller / safety PLC."""

    workspace: Workspace
    keep_out_zones: tuple[BoxZone, ...] = ()
    safety_planes: tuple[SafetyPlane, ...] = ()
    reduced_speed_zones: tuple[BoxZone, ...] = ()
    max_speed_m_s: float | None = None
    max_speed_rad_s: float | None = None
    revision: str | None = None

    def __post_init__(self) -> None:
        _check_positive("max_speed_m_s", self.max_speed_m_s)
        _check_positive("max_speed_rad_s", self.max_speed_rad_s)
        for zone in self.keep_out_zones:
            if zone.max_speed_m_s is not None:
                raise ValueError(
                    f"keep-out zone {zone.name!r} must not specify max_speed_m_s; "
                    "use reduced_speed_zones instead"
                )
        for zone in self.reduced_speed_zones:
            if zone.max_speed_m_s is None:
                raise ValueError(f"reduced speed zone {zone.name!r} must specify max_speed_m_s")


@dataclass(frozen=True, slots=True)
class SafetyLimits:
    """Effective or adapter-configured limits."""

    workspace: Workspace | None = None
    keep_out_zones: tuple[BoxZone, ...] = ()
    safety_planes: tuple[SafetyPlane, ...] = ()
    reduced_speed_zones: tuple[BoxZone, ...] = ()
    max_step_m: float | None = 0.01
    max_step_rad: float | None = 0.05
    max_speed_m_s: float | None = None
    max_speed_rad_s: float | None = None
    max_path_length_m: float | None = None
    max_waypoints: int = 100
    skill_timeout_s: float = 10.0
    # How long a stop may take before the robot is reported as possibly still moving.
    stop_timeout_s: float = 2.0
    source: LimitsSource = "adapter"
    revision: str | None = None

    def __post_init__(self) -> None:
        _check_positive("max_step_m", self.max_step_m)
        _check_positive("max_step_rad", self.max_step_rad)
        _check_positive("max_speed_m_s", self.max_speed_m_s)
        _check_positive("max_speed_rad_s", self.max_speed_rad_s)
        _check_positive("max_path_length_m", self.max_path_length_m)
        _check_positive("skill_timeout_s", self.skill_timeout_s)
        _check_positive("stop_timeout_s", self.stop_timeout_s)
        if (
            isinstance(self.max_waypoints, bool)
            or not isinstance(self.max_waypoints, int)
            or self.max_waypoints < 1
        ):
            raise ValueError("max_waypoints must be an integer >= 1")
        if self.source not in ("adapter", "controller", "merged"):
            raise ValueError(f"unsupported limits source {self.source!r}")
        for zone in self.keep_out_zones:
            if zone.max_speed_m_s is not None:
                raise ValueError(
                    f"keep-out zone {zone.name!r} must not specify max_speed_m_s; "
                    "use reduced_speed_zones instead"
                )
        for zone in self.reduced_speed_zones:
            if zone.max_speed_m_s is None:
                raise ValueError(f"reduced speed zone {zone.name!r} must specify max_speed_m_s")

    def as_dict(self, *, path: bool = False) -> dict[str, float | int]:
        if path:
            data: dict[str, float | int] = {"max_waypoints": self.max_waypoints}
            if self.max_path_length_m is not None:
                data["max_path_length_m"] = self.max_path_length_m
            return data
        data = {}
        if self.max_step_m is not None:
            data["max_step_m"] = self.max_step_m
        if self.max_step_rad is not None:
            data["max_step_rad"] = self.max_step_rad
        return data

    def check_pose(self, pose: Pose) -> tuple[FailureCode, str] | None:
        """Check whether ``pose`` lies inside ``workspace`` and respects all zones/planes."""
        if self.workspace is None:
            raise ValueError("SafetyLimits has no resolved workspace")
        if pose.frame != self.workspace.frame:
            raise ValueError(
                f"pose.frame {pose.frame!r} does not match workspace frame {self.workspace.frame!r}"
            )
        if not self.workspace.contains(pose.position):
            return FailureCode.OUT_OF_WORKSPACE, "target position is outside the workspace box"
        for zone in self.keep_out_zones:
            if zone.contains(pose.position):
                return (
                    FailureCode.OUT_OF_WORKSPACE,
                    f"position enters keep-out zone {zone.name!r}",
                )
        for plane in self.safety_planes:
            if not plane.allows(pose.position):
                return (
                    FailureCode.OUT_OF_WORKSPACE,
                    f"position violates safety plane {plane.name!r}",
                )
        return None

    def check_move(self, current: Pose, target: Pose) -> tuple[FailureCode, str] | None:
        """Return why ``target`` is refused, or None when it may run unchanged.

        Both poses must already be in ``workspace.frame``.
        """
        refusal = self.check_pose(target)
        if refusal is not None:
            return refusal
        if self.max_step_m is not None:
            distance = math.dist(current.position, target.position)
            if distance > self.max_step_m:
                return (
                    FailureCode.STEP_TOO_LARGE,
                    f"move of {distance:.4f} m exceeds max_step_m {self.max_step_m}",
                )
        if self.max_step_rad is not None:
            angle = rotation_angle(current.orientation, target.orientation)
            if angle > self.max_step_rad:
                return (
                    FailureCode.STEP_TOO_LARGE,
                    f"rotation of {angle:.4f} rad exceeds max_step_rad {self.max_step_rad}",
                )
        return None

    def check_path(
        self, current: Pose, waypoints: Sequence[Pose]
    ) -> tuple[FailureCode, str] | None:
        """Return why ``waypoints`` is refused, or None when the path may be planned/run.

        All poses must already be in ``workspace.frame``.
        """
        if not waypoints:
            raise ValueError("waypoints must not be empty")
        if len(waypoints) > self.max_waypoints:
            return (
                FailureCode.PATH_TOO_LONG,
                f"path has {len(waypoints)} waypoints, "
                f"exceeding max_waypoints {self.max_waypoints}",
            )
        for index, waypoint in enumerate(waypoints):
            refusal = self.check_pose(waypoint)
            if refusal is not None:
                return refusal[0], f"waypoint {index}: {refusal[1]}"
        if self.max_path_length_m is not None:
            length = 0.0
            prev = current.position
            for waypoint in waypoints:
                length += math.dist(prev, waypoint.position)
                prev = waypoint.position
            if length > self.max_path_length_m:
                return (
                    FailureCode.PATH_TOO_LONG,
                    f"path length {length:.4f} m exceeds "
                    f"max_path_length_m {self.max_path_length_m}",
                )
        return None


def resolve_limits(
    controller: ControllerLimits | None,
    adapter: SafetyLimits | None,
    *,
    unbounded_steps_default: bool = False,
) -> SafetyLimits:
    """Resolve effective ``SafetyLimits`` from controller and/or adapter config.

    Physical bounds from ``controller`` may never be loosened by ``adapter``;
    any looser adapter workspace or speed limit raises ``ValueError`` at startup.
    """
    if controller is None:
        if adapter is None or adapter.workspace is None:
            raise ValueError(
                "SafetyLimits with a workspace is required when the backend does not provide "
                "controller_limits()"
            )
        return replace(adapter, source="adapter")

    if adapter is None:
        return SafetyLimits(
            workspace=controller.workspace,
            keep_out_zones=controller.keep_out_zones,
            safety_planes=controller.safety_planes,
            reduced_speed_zones=controller.reduced_speed_zones,
            max_step_m=None if unbounded_steps_default else 0.01,
            max_step_rad=None if unbounded_steps_default else 0.05,
            max_speed_m_s=controller.max_speed_m_s,
            max_speed_rad_s=controller.max_speed_rad_s,
            source="controller",
            revision=controller.revision,
        )

    if adapter.workspace is None:
        workspace = controller.workspace
    else:
        if adapter.workspace.frame != controller.workspace.frame:
            raise ValueError(
                f"adapter workspace frame {adapter.workspace.frame!r} does not match "
                f"controller frame {controller.workspace.frame!r}"
            )
        if not controller.workspace.contains_workspace(adapter.workspace):
            raise ValueError("adapter workspace extends outside controller workspace")
        workspace = adapter.workspace

    if (
        adapter.max_speed_m_s is not None
        and controller.max_speed_m_s is not None
        and adapter.max_speed_m_s > controller.max_speed_m_s
    ):
        raise ValueError(
            f"adapter max_speed_m_s {adapter.max_speed_m_s} exceeds "
            f"controller max_speed_m_s {controller.max_speed_m_s}"
        )
    max_speed_m_s = (
        adapter.max_speed_m_s if adapter.max_speed_m_s is not None else controller.max_speed_m_s
    )

    if (
        adapter.max_speed_rad_s is not None
        and controller.max_speed_rad_s is not None
        and adapter.max_speed_rad_s > controller.max_speed_rad_s
    ):
        raise ValueError(
            f"adapter max_speed_rad_s {adapter.max_speed_rad_s} exceeds "
            f"controller max_speed_rad_s {controller.max_speed_rad_s}"
        )
    max_speed_rad_s = (
        adapter.max_speed_rad_s
        if adapter.max_speed_rad_s is not None
        else controller.max_speed_rad_s
    )

    if controller.max_speed_m_s is not None:
        for zone in adapter.reduced_speed_zones:
            assert zone.max_speed_m_s is not None
            if zone.max_speed_m_s > controller.max_speed_m_s:
                raise ValueError(
                    f"adapter reduced speed zone {zone.name!r} max_speed_m_s "
                    f"{zone.max_speed_m_s} exceeds controller max_speed_m_s "
                    f"{controller.max_speed_m_s}"
                )

    return SafetyLimits(
        workspace=workspace,
        keep_out_zones=controller.keep_out_zones + adapter.keep_out_zones,
        safety_planes=controller.safety_planes + adapter.safety_planes,
        reduced_speed_zones=controller.reduced_speed_zones + adapter.reduced_speed_zones,
        max_step_m=adapter.max_step_m,
        max_step_rad=adapter.max_step_rad,
        max_speed_m_s=max_speed_m_s,
        max_speed_rad_s=max_speed_rad_s,
        max_path_length_m=adapter.max_path_length_m,
        max_waypoints=adapter.max_waypoints,
        skill_timeout_s=adapter.skill_timeout_s,
        stop_timeout_s=adapter.stop_timeout_s,
        source="merged",
        revision=controller.revision,
    )


def rotation_angle(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Smallest angle in radians between two unit quaternions."""
    dot = abs(sum(x * y for x, y in zip(a, b, strict=True)))
    return 2.0 * math.acos(min(1.0, dot))
