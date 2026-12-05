"""Skill requests and results: the wire contract every robot shares.

A request is ``{"skill": <name>, "args": {...}}``. Parsing validates shape,
types, units, and supported skills; whether a move is safe is decided by
``SafetyLimits`` and the backend's planner/controller.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from a2a_adapter import UserFacingError


class Skill(StrEnum):
    OBSERVE = "observe"
    MOVE_TO = "move_to"
    MOVE_PATH = "move_path"
    OPEN = "open"
    CLOSE = "close"
    STOP = "stop"


MOTION_SKILLS = frozenset({Skill.MOVE_TO, Skill.MOVE_PATH, Skill.OPEN, Skill.CLOSE})


class FailureCode(StrEnum):
    """Why a skill that ran (or was refused before moving) did not succeed."""

    STEP_TOO_LARGE = "step_too_large"
    PATH_TOO_LONG = "path_too_long"
    OUT_OF_WORKSPACE = "out_of_workspace"
    BUSY = "busy"
    STOPPED = "stopped"
    TIMEOUT = "timeout"
    SLIPPED = "slipped"
    UNREACHABLE = "unreachable"
    SINGULARITY = "singularity"
    CONFIGURATION_CHANGE = "configuration_change"
    COLLISION = "collision"
    NOT_SETTLED = "not_settled"
    SAFETY_STOPPED = "safety_stopped"


class SafetyMode(StrEnum):
    """Live safety state reported by a robot controller."""

    NORMAL = "normal"
    REDUCED = "reduced"
    PROTECTIVE_STOP = "protective_stop"
    ESTOP = "estop"
    FAULT = "fault"


BLOCKING_SAFETY_MODES = frozenset({SafetyMode.PROTECTIVE_STOP, SafetyMode.ESTOP, SafetyMode.FAULT})


@dataclass(frozen=True, slots=True)
class SafetyState:
    """Runtime safety status read from the robot controller."""

    mode: SafetyMode = SafetyMode.NORMAL
    speed_scale: float = 1.0
    detail: str | None = None
    limits_revision: str | None = None
    frames_revision: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.speed_scale, bool)
            or not isinstance(self.speed_scale, int | float)
            or not math.isfinite(self.speed_scale)
            or not (0.0 <= self.speed_scale <= 1.0)
        ):
            raise ValueError("speed_scale must be a finite number in [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "mode": self.mode.value,
            "speed_scale": float(self.speed_scale),
        }
        if self.detail is not None:
            data["detail"] = self.detail
        if self.limits_revision is not None:
            data["limits_revision"] = self.limits_revision
        if self.frames_revision is not None:
            data["frames_revision"] = self.frames_revision
        return data


class RequestError(UserFacingError, ValueError):
    """The request is malformed. The A2A task fails with this message; nothing moves."""


@dataclass(frozen=True, slots=True)
class Pose:
    """Position in metres and a unit quaternion (w, x, y, z), in a named frame."""

    frame: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "units": "m",
            "position": list(self.position),
            "orientation": {"quaternion": list(self.orientation)},
        }


@dataclass(frozen=True, slots=True)
class SkillRequest:
    skill: Skill
    hand: str | None = None
    pose: Pose | None = None
    waypoints: tuple[Pose, ...] | None = None
    blend_radius_m: float = 0.0
    speed_scale: float = 1.0
    frame: str | None = None
    tool: str | None = None


@dataclass(slots=True)
class SkillResult:
    """The one result shape every skill returns."""

    skill: Skill
    success: bool
    failure_code: FailureCode | None = None
    detail: str | None = None
    final_pose: dict[str, Any] = field(default_factory=dict)
    contact: dict[str, Any] = field(default_factory=dict)
    held: dict[str, bool] = field(default_factory=dict)
    tool: dict[str, str] | None = None
    configuration: dict[str, str] | None = None
    limits: dict[str, float | int] | None = None
    safety: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data["tool"] is None:
            del data["tool"]
        if data["configuration"] is None:
            del data["configuration"]
        if data["limits"] is None:
            del data["limits"]
        if data["safety"] is None:
            del data["safety"]
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def parse_request(
    payload: Any,
    hands: frozenset[str],
    *,
    supported_skills: frozenset[Skill] | None = None,
    gripper_hands: frozenset[str] | None = None,
) -> SkillRequest:
    """Validate a decoded request against the robot's hands and capabilities."""
    if not isinstance(payload, dict):
        raise RequestError('request must be a JSON object: {"skill": ..., "args": {...}}')
    unknown = set(payload) - {"skill", "args"}
    if unknown:
        raise RequestError(f"unknown request fields: {sorted(unknown)}")
    try:
        skill = Skill(payload.get("skill"))
    except ValueError:
        raise RequestError(f"skill must be one of {[s.value for s in Skill]}") from None
    if supported_skills is not None and skill not in supported_skills:
        raise RequestError(f"skill {skill.value!r} is not supported by this robot")

    args = payload.get("args", {})
    if not isinstance(args, dict):
        raise RequestError("args must be a JSON object")

    if skill is Skill.STOP:
        _reject_extra(args, set())
        return SkillRequest(skill)
    if skill is Skill.OBSERVE:
        _reject_extra(args, {"frame"})
        frame = _parse_optional_name(args.get("frame"), "frame")
        return SkillRequest(skill, frame=frame)

    hand = args.get("hand")
    if hand not in hands:
        raise RequestError(f"hand must be one of {sorted(hands)}")
    if skill is Skill.MOVE_TO:
        _reject_extra(args, {"hand", "pose", "tool"})
        tool = _parse_optional_name(args.get("tool"), "tool")
        return SkillRequest(skill, hand, _parse_pose(args.get("pose")), tool=tool)
    if skill is Skill.MOVE_PATH:
        _reject_extra(args, {"hand", "waypoints", "blend_radius_m", "speed_scale", "tool"})
        waypoints = _parse_waypoints(args.get("waypoints"))
        blend_radius_m = _parse_blend_radius(args.get("blend_radius_m", 0.0))
        speed_scale = _parse_speed_scale(args.get("speed_scale", 1.0))
        tool = _parse_optional_name(args.get("tool"), "tool")
        return SkillRequest(
            skill,
            hand,
            waypoints=waypoints,
            blend_radius_m=blend_radius_m,
            speed_scale=speed_scale,
            tool=tool,
        )

    _reject_extra(args, {"hand"})
    if gripper_hands is not None and hand not in gripper_hands:
        raise RequestError(f"hand {hand!r} has no gripper")
    return SkillRequest(skill, hand)


def _reject_extra(args: dict[str, Any], allowed: set[str]) -> None:
    extra = set(args) - allowed
    if extra:
        raise RequestError(f"unexpected args: {sorted(extra)}")


def _parse_optional_name(raw: Any, field_name: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw:
        raise RequestError(f"{field_name} must be a non-empty string")
    return raw


def _parse_waypoints(raw: Any) -> tuple[Pose, ...]:
    if not isinstance(raw, list) or not raw:
        raise RequestError("waypoints must be a non-empty list of poses")
    return tuple(_parse_pose(item) for item in raw)


def _parse_blend_radius(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
        raise RequestError("blend_radius_m must be a finite non-negative number")
    value = float(raw)
    if value < 0.0:
        raise RequestError("blend_radius_m must be a finite non-negative number")
    return value


def _parse_speed_scale(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
        raise RequestError("speed_scale must be a finite number in (0, 1]")
    value = float(raw)
    if not (0.0 < value <= 1.0):
        raise RequestError("speed_scale must be a finite number in (0, 1]")
    return value


def _parse_pose(raw: Any) -> Pose:
    if not isinstance(raw, dict):
        raise RequestError("pose must be an object with frame, units, position and orientation")
    missing = {"frame", "units", "position", "orientation"} - set(raw)
    if missing:
        raise RequestError(f"pose is missing {sorted(missing)}")
    frame = raw["frame"]
    if not isinstance(frame, str) or not frame:
        raise RequestError("pose.frame must be a non-empty string")
    if raw["units"] != "m":
        raise RequestError('pose.units must be "m"')
    position = _numbers(raw["position"], 3, "pose.position")
    orientation = raw["orientation"]
    if not isinstance(orientation, dict) or set(orientation) != {"quaternion"}:
        raise RequestError('pose.orientation must be {"quaternion": [w, x, y, z]}')
    quaternion = _numbers(orientation["quaternion"], 4, "pose.orientation.quaternion")
    if abs(math.sqrt(sum(q * q for q in quaternion)) - 1.0) > 1e-3:
        raise RequestError("pose.orientation.quaternion must be a unit quaternion")
    return Pose(frame, position, quaternion)  # type: ignore[arg-type]


def _numbers(raw: Any, count: int, name: str) -> tuple[float, ...]:
    if (
        not isinstance(raw, list)
        or len(raw) != count
        or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in raw)
        or not all(math.isfinite(v) for v in raw)
    ):
        raise RequestError(f"{name} must be a list of {count} finite numbers")
    return tuple(float(v) for v in raw)
