"""Coordinate frames: work frames (user/fixture frames) and tool frames (TCPs).

All rigid-body math uses the Python standard library only (no NumPy in core).
Quaternions follow Hamilton ``(w, x, y, z)`` order, matching ``a2a_robots.Pose``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .limits import LimitsSource, rotation_angle
from .skills import Pose

_IDENTITY_POS: tuple[float, float, float] = (0.0, 0.0, 0.0)
_IDENTITY_QUAT: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

Position = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]


def _check_name(label: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")


def _check_position(label: str, value: Position) -> Position:
    if len(value) != 3 or any(
        isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in value
    ):
        raise ValueError(f"{label} position must be 3 finite numbers")
    return (float(value[0]), float(value[1]), float(value[2]))


def quat_normalize(q: Quaternion) -> Quaternion:
    """Normalize a quaternion and canonicalize its sign so ``q`` and ``-q`` match."""
    w, x, y, z = (float(v) for v in q)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("quaternion cannot be zero or non-finite")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    for comp in (w, x, y, z):
        if abs(comp) > 1e-12:
            if comp < 0.0:
                w, x, y, z = -w, -x, -y, -z
            break
    return (w, x, y, z)


def _check_quaternion(label: str, value: Quaternion) -> Quaternion:
    if len(value) != 4 or any(
        isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in value
    ):
        raise ValueError(f"{label} orientation must be 4 finite numbers")
    norm = math.sqrt(sum(float(v) * float(v) for v in value))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"{label} orientation must be a unit quaternion")
    return quat_normalize((float(value[0]), float(value[1]), float(value[2]), float(value[3])))


def quat_mul(a: Quaternion, b: Quaternion) -> Quaternion:
    """Hamilton product ``a * b`` of two unit quaternions ``(w, x, y, z)``."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return quat_normalize(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )
    )


def quat_inv(q: Quaternion) -> Quaternion:
    """Inverse (conjugate) of a unit quaternion ``(w, x, y, z)``."""
    w, x, y, z = quat_normalize(q)
    return quat_normalize((w, -x, -y, -z))


def quat_rotate(q: Quaternion, v: Position) -> Position:
    """Rotate 3D vector ``v`` by unit quaternion ``q = (w, x, y, z)``."""
    w, qx, qy, qz = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    )


def compose_transform(
    p1: Position, q1: Quaternion, p2: Position, q2: Quaternion
) -> tuple[Position, Quaternion]:
    """Compose rigid transforms ``T_1 * T_2``."""
    rot = quat_rotate(q1, p2)
    pos = (p1[0] + rot[0], p1[1] + rot[1], p1[2] + rot[2])
    return pos, quat_mul(q1, q2)


def invert_transform(p: Position, q: Quaternion) -> tuple[Position, Quaternion]:
    """Invert rigid transform ``T`` to ``T^{-1}``."""
    q_inv = quat_inv(q)
    rot_p = quat_rotate(q_inv, p)
    return (-rot_p[0], -rot_p[1], -rot_p[2]), q_inv


def transforms_close(
    p1: Position,
    q1: Quaternion,
    p2: Position,
    q2: Quaternion,
    *,
    pos_tol: float = 1e-6,
    rot_tol: float = 1e-6,
) -> bool:
    """Geometric SE(3) equality (treats ``q`` and ``-q`` as identical)."""
    return math.dist(p1, p2) <= pos_tol and rotation_angle(q1, q2) <= rot_tol


@dataclass(frozen=True, slots=True)
class WorkFrame:
    """A named work/user/fixture frame defined relative to ``parent``.

    ``position`` (m) and unit quaternion ``orientation`` ``(w, x, y, z)`` give
    ``T_{parent -> name}``, mapping poses expressed in ``name`` into ``parent``.
    """

    name: str
    parent: str
    position: Position = _IDENTITY_POS
    orientation: Quaternion = _IDENTITY_QUAT

    def __post_init__(self) -> None:
        _check_name("work frame name", self.name)
        _check_name(f"work frame {self.name!r} parent", self.parent)
        if self.name == self.parent:
            raise ValueError(f"work frame {self.name!r} cannot be its own parent")
        object.__setattr__(
            self, "position", _check_position(f"work frame {self.name!r}", self.position)
        )
        object.__setattr__(
            self, "orientation", _check_quaternion(f"work frame {self.name!r}", self.orientation)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent": self.parent,
            "position": [float(v) for v in self.position],
            "orientation": {"quaternion": [float(v) for v in self.orientation]},
        }


@dataclass(frozen=True, slots=True)
class ToolFrame:
    """A named tool center point (TCP) offset relative to a hand's mount/flange frame.

    ``position`` (m) and unit quaternion ``orientation`` ``(w, x, y, z)`` give
    ``T_{mount_frame -> tcp}``.
    """

    name: str
    mount_frame: str = "flange"
    position: Position = _IDENTITY_POS
    orientation: Quaternion = _IDENTITY_QUAT

    def __post_init__(self) -> None:
        _check_name("tool frame name", self.name)
        _check_name(f"tool frame {self.name!r} mount_frame", self.mount_frame)
        object.__setattr__(
            self, "position", _check_position(f"tool frame {self.name!r}", self.position)
        )
        object.__setattr__(
            self, "orientation", _check_quaternion(f"tool frame {self.name!r}", self.orientation)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mount_frame": self.mount_frame,
            "position": [float(v) for v in self.position],
            "orientation": {"quaternion": [float(v) for v in self.orientation]},
        }


@dataclass(frozen=True, slots=True)
class FrameCatalog:
    """Named work frames and per-hand tool frames (TCPs) for a robot cell."""

    base_frame: str | None = None
    work_frames: tuple[WorkFrame, ...] = ()
    tools: Mapping[str, tuple[ToolFrame, ...]] = field(default_factory=dict)
    active_tools: Mapping[str, str] = field(default_factory=dict)
    source: LimitsSource = "adapter"
    revision: str | None = None
    _resolved_work: Mapping[str, tuple[Position, Quaternion]] = field(
        default_factory=dict, repr=False, compare=False
    )
    _tools_by_name: Mapping[str, Mapping[str, ToolFrame]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.base_frame is not None:
            _check_name("base_frame", self.base_frame)
        if self.source not in ("adapter", "controller", "merged"):
            raise ValueError(f"unsupported frames source {self.source!r}")

        wf_tuple = tuple(self.work_frames)
        seen_wf: set[str] = set()
        for wf in wf_tuple:
            if not isinstance(wf, WorkFrame):
                raise ValueError(f"work_frames entries must be WorkFrame, got {wf!r}")
            if self.base_frame is not None and wf.name == self.base_frame:
                raise ValueError(f"work frame {wf.name!r} cannot shadow base_frame")
            if wf.name in seen_wf:
                raise ValueError(f"duplicate work frame name {wf.name!r}")
            seen_wf.add(wf.name)
        object.__setattr__(self, "work_frames", wf_tuple)

        frozen_tools: dict[str, tuple[ToolFrame, ...]] = {}
        tools_by_name: dict[str, Mapping[str, ToolFrame]] = {}
        for hand, tool_seq in self.tools.items():
            _check_name("hand name in tools", hand)
            t_tuple = tuple(tool_seq)
            by_name: dict[str, ToolFrame] = {}
            for tool in t_tuple:
                if not isinstance(tool, ToolFrame):
                    raise ValueError(f"tools[{hand!r}] entries must be ToolFrame, got {tool!r}")
                if tool.name in by_name:
                    raise ValueError(f"duplicate tool frame {tool.name!r} for hand {hand!r}")
                by_name[tool.name] = tool
            frozen_tools[hand] = t_tuple
            tools_by_name[hand] = MappingProxyType(by_name)
        object.__setattr__(self, "tools", MappingProxyType(frozen_tools))
        object.__setattr__(self, "_tools_by_name", MappingProxyType(tools_by_name))

        frozen_active: dict[str, str] = {}
        for hand, active in self.active_tools.items():
            _check_name("hand name in active_tools", hand)
            _check_name(f"active_tools[{hand!r}]", active)
            if hand in tools_by_name and active not in tools_by_name[hand]:
                raise ValueError(f"active tool {active!r} is not in tools[{hand!r}]")
            frozen_active[hand] = active
        object.__setattr__(self, "active_tools", MappingProxyType(frozen_active))
        object.__setattr__(self, "_resolved_work", MappingProxyType(dict(self._resolved_work)))

    def known_work_frames(self) -> frozenset[str]:
        if self.base_frame is None:
            raise ValueError("FrameCatalog has no resolved base_frame")
        return frozenset({self.base_frame, *(wf.name for wf in self.work_frames)})

    def tool_names(self, hand: str) -> frozenset[str]:
        return frozenset(self._tools_by_name.get(hand, ()))

    def tool(self, hand: str, name: str) -> ToolFrame:
        hand_tools = self._tools_by_name.get(hand)
        if hand_tools is None or name not in hand_tools:
            raise KeyError(f"unknown tool {name!r} for hand {hand!r}")
        return hand_tools[name]

    def _work_transform(self, frame_name: str) -> tuple[Position, Quaternion]:
        if self.base_frame is None:
            raise ValueError("FrameCatalog has no resolved base_frame")
        if frame_name == self.base_frame:
            return _IDENTITY_POS, _IDENTITY_QUAT
        if frame_name in self._resolved_work:
            return self._resolved_work[frame_name]
        resolved = _flatten_work_frames(self.work_frames, self.base_frame)
        if frame_name not in resolved:
            raise ValueError(f"unknown work frame {frame_name!r}")
        return resolved[frame_name]

    def to_base(self, pose: Pose) -> Pose:
        """Transform ``pose`` from any registered work frame into ``base_frame``."""
        if self.base_frame is None:
            raise ValueError("FrameCatalog has no resolved base_frame")
        if pose.frame == self.base_frame:
            return pose
        wf_pos, wf_quat = self._work_transform(pose.frame)
        pos, ori = compose_transform(
            wf_pos, wf_quat, pose.position, quat_normalize(pose.orientation)
        )
        return Pose(self.base_frame, pos, ori)

    def from_base(self, pose: Pose, target_frame: str) -> Pose:
        """Transform ``pose`` from ``base_frame`` into ``target_frame``."""
        if self.base_frame is None:
            raise ValueError("FrameCatalog has no resolved base_frame")
        if pose.frame != self.base_frame:
            raise ValueError(
                f"pose.frame {pose.frame!r} does not match base_frame {self.base_frame!r}"
            )
        if target_frame == self.base_frame:
            return pose
        wf_pos, wf_quat = self._work_transform(target_frame)
        inv_pos, inv_quat = invert_transform(wf_pos, wf_quat)
        pos, ori = compose_transform(
            inv_pos, inv_quat, pose.position, quat_normalize(pose.orientation)
        )
        return Pose(target_frame, pos, ori)

    def convert_tool_pose(self, hand: str, pose: Pose, from_tool: str, to_tool: str) -> Pose:
        """Convert a pose of ``from_tool`` on ``hand`` to the equivalent pose of ``to_tool``."""
        if from_tool == to_tool:
            return pose
        t_from = self.tool(hand, from_tool)
        t_to = self.tool(hand, to_tool)
        if t_from.mount_frame != t_to.mount_frame:
            raise ValueError(
                f"cannot convert between tools {from_tool!r} ({t_from.mount_frame!r}) "
                f"and {to_tool!r} ({t_to.mount_frame!r}) with different mount frames"
            )
        inv_pos, inv_quat = invert_transform(t_from.position, t_from.orientation)
        mount_pos, mount_quat = compose_transform(
            pose.position, quat_normalize(pose.orientation), inv_pos, inv_quat
        )
        new_pos, new_quat = compose_transform(
            mount_pos, mount_quat, t_to.position, t_to.orientation
        )
        return Pose(pose.frame, new_pos, new_quat)

    def to_dict(self, *, supports_tool_selection: bool = False) -> dict[str, Any]:
        if self.base_frame is None:
            raise ValueError("FrameCatalog has no resolved base_frame")
        tools_dict: dict[str, Any] = {}
        for hand in sorted(self.tools):
            tool_tuple = self.tools[hand]
            if not tool_tuple:
                continue
            tools_dict[hand] = {
                "active": self.active_tools.get(hand),
                "supports_selection": supports_tool_selection and len(tool_tuple) > 1,
                "frames": {t.name: t.to_dict() for t in tool_tuple},
            }
        return {
            "source": self.source,
            "revision": self.revision,
            "base_frame": self.base_frame,
            "work_frames": {wf.name: wf.to_dict() for wf in self.work_frames},
            "tools": tools_dict,
        }


def _flatten_work_frames(
    work_frames: tuple[WorkFrame, ...], base_frame: str
) -> dict[str, tuple[Position, Quaternion]]:
    """Resolve acyclic parent chains to flat ``T_{base_frame -> name}`` transforms."""
    by_name = {wf.name: wf for wf in work_frames}
    resolved: dict[str, tuple[Position, Quaternion]] = {}

    def resolve_one(name: str, stack: list[str]) -> tuple[Position, Quaternion]:
        if name == base_frame:
            return _IDENTITY_POS, _IDENTITY_QUAT
        if name in resolved:
            return resolved[name]
        if name in stack:
            cycle = " -> ".join([*stack, name])
            raise ValueError(f"work frame parent cycle detected: {cycle}")
        wf = by_name.get(name)
        if wf is None:
            raise ValueError(
                f"work frame {stack[-1]!r} references unknown parent {name!r} "
                f"(base_frame is {base_frame!r})"
            )
        parent_pos, parent_quat = resolve_one(wf.parent, [*stack, name])
        flat = compose_transform(parent_pos, parent_quat, wf.position, wf.orientation)
        resolved[name] = flat
        return flat

    for wf in work_frames:
        resolve_one(wf.name, [])
    return resolved


def resolve_frames(
    controller: FrameCatalog | None,
    adapter: FrameCatalog | None,
    *,
    base_frame: str,
    hands: frozenset[str],
    supports_tool_selection: bool = False,
) -> FrameCatalog:
    """Resolve effective ``FrameCatalog`` from backend/controller and/or adapter config.

    Rules:
    - ``base_frame`` must match ``SafetyLimits.workspace.frame``.
    - Work frames from ``adapter`` are additive and may not conflict with ``controller``.
    - Tool frames are backend/controller-owned: ``adapter`` may pin/assert expected
      tools (raising ``ValueError`` on mismatch) but cannot invent tools unknown to the
      backend.
    - Multi-tool hands require ``supports_tool_selection=True`` and a shared mount frame.
    """
    _check_name("base_frame", base_frame)

    if controller is not None:
        if controller.base_frame != base_frame:
            raise ValueError(
                f"controller frames base_frame {controller.base_frame!r} does not match "
                f"workspace frame {base_frame!r}"
            )
        _check_known_hands("controller", controller, hands)

    if adapter is not None:
        if adapter.base_frame is not None and adapter.base_frame != base_frame:
            raise ValueError(
                f"adapter frames base_frame {adapter.base_frame!r} does not match "
                f"workspace frame {base_frame!r}"
            )
        _check_known_hands("adapter", adapter, hands)

    # Merge work frames: controller first, additive non-conflicting adapter frames.
    merged_wf_list: list[WorkFrame] = []
    ctrl_wf_by_name: dict[str, WorkFrame] = {}
    if controller is not None:
        for wf in controller.work_frames:
            if wf.name == base_frame:
                raise ValueError(f"work frame {wf.name!r} cannot shadow base_frame")
            ctrl_wf_by_name[wf.name] = wf
            merged_wf_list.append(wf)

    if adapter is not None:
        for wf in adapter.work_frames:
            if wf.name == base_frame:
                raise ValueError(f"work frame {wf.name!r} cannot shadow base_frame")
            existing = ctrl_wf_by_name.get(wf.name)
            if existing is not None:
                if existing.parent != wf.parent or not transforms_close(
                    existing.position, existing.orientation, wf.position, wf.orientation
                ):
                    raise ValueError(
                        f"adapter work frame {wf.name!r} conflicts with controller work frame"
                    )
                continue
            merged_wf_list.append(wf)

    merged_work_frames = tuple(merged_wf_list)
    flat_work = _flatten_work_frames(merged_work_frames, base_frame)

    # Tool frames: backend/controller-owned; adapter may only pin/assert exact matches.
    ctrl_tools: dict[str, tuple[ToolFrame, ...]] = (
        {h: t for h, t in controller.tools.items() if t} if controller is not None else {}
    )
    ctrl_active: dict[str, str] = dict(controller.active_tools) if controller is not None else {}
    for hand, active_name in ctrl_active.items():
        if hand not in ctrl_tools or active_name not in {t.name for t in ctrl_tools[hand]}:
            raise ValueError(
                f"controller active tool {active_name!r} for hand {hand!r} is not declared in tools"
            )
    for hand, tool_tuple in ctrl_tools.items():
        if hand not in ctrl_active:
            if len(tool_tuple) == 1:
                ctrl_active[hand] = tool_tuple[0].name
            else:
                raise ValueError(
                    f"hand {hand!r} defines multiple tools and must specify active_tools[{hand!r}]"
                )
        if len(tool_tuple) > 1:
            if not supports_tool_selection:
                raise ValueError(
                    f"hand {hand!r} defines multiple tool frames, "
                    "which requires backend.supports_tool_selection=True"
                )
            mounts = {t.mount_frame for t in tool_tuple}
            if len(mounts) > 1:
                raise ValueError(
                    f"all tool frames for hand {hand!r} must share one mount_frame, "
                    f"got {sorted(mounts)}"
                )

    if adapter is not None:
        for hand, tool_tuple in adapter.tools.items():
            ctrl_by_name = {t.name: t for t in ctrl_tools.get(hand, ())}
            for tool in tool_tuple:
                ctrl_tool = ctrl_by_name.get(tool.name)
                if ctrl_tool is None:
                    raise ValueError(
                        f"adapter cannot define tool frame {tool.name!r} for hand {hand!r} "
                        "not declared by the backend"
                    )
                if ctrl_tool.mount_frame != tool.mount_frame or not transforms_close(
                    ctrl_tool.position, ctrl_tool.orientation, tool.position, tool.orientation
                ):
                    raise ValueError(
                        f"adapter tool frame {tool.name!r} for hand {hand!r} "
                        "conflicts with backend tool frame"
                    )
        for hand, active_name in adapter.active_tools.items():
            if ctrl_active.get(hand) != active_name:
                raise ValueError(
                    f"adapter active tool {active_name!r} for hand {hand!r} does not match "
                    f"backend active tool {ctrl_active.get(hand)!r}"
                )

    source: LimitsSource
    if controller is None:
        source = "adapter"
    elif adapter is None:
        source = "controller"
    else:
        source = "merged"

    revision = (
        controller.revision
        if controller is not None and controller.revision is not None
        else (adapter.revision if adapter is not None else None)
    )
    return FrameCatalog(
        base_frame=base_frame,
        work_frames=merged_work_frames,
        tools=ctrl_tools,
        active_tools=ctrl_active,
        source=source,
        revision=revision,
        _resolved_work=flat_work,
    )


def _check_known_hands(label: str, catalog: FrameCatalog, hands: frozenset[str]) -> None:
    bad_tools = set(catalog.tools) - hands
    if bad_tools:
        raise ValueError(f"{label} frames references unknown hand(s) in tools: {sorted(bad_tools)}")
    bad_active = set(catalog.active_tools) - hands
    if bad_active:
        raise ValueError(
            f"{label} frames references unknown hand(s) in active_tools: {sorted(bad_active)}"
        )
