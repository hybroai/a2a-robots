"""A2A adapter that exposes one robot through a2a-adapter."""

from __future__ import annotations

import json
from typing import Any

from a2a.types import Part
from a2a_adapter import AdapterMetadata, BaseA2AAdapter, CancelledByAdapterError, serve_agent
from google.protobuf import json_format, struct_pb2

from .backend import RobotBackend
from .controller import RobotController, SkillCancelled
from .frames import FrameCatalog
from .limits import SafetyLimits
from .planning import PathCheck
from .skills import RequestError, Skill, parse_request

JSON = "application/json"
_EXAMPLE_POSE = {
    "frame": "world",
    "units": "m",
    "position": [0.30, -0.20, 0.15],
    "orientation": {"quaternion": [1, 0, 0, 0]},
}
_EXAMPLE_POSE_2 = {
    "frame": "world",
    "units": "m",
    "position": [0.40, -0.10, 0.20],
    "orientation": {"quaternion": [1, 0, 0, 0]},
}
_EXAMPLE_RESULT = (
    '{"skill": "%s", "success": true, "failure_code": null, "detail": null, '
    '"final_pose": {"right": {...}}, "contact": {"right": {...}}, "held": {"right": false}}'
)


SAFETY_LIMITS_EXTENSION = "https://github.com/hybroai/a2a-robots/extensions/safety-limits/v2"
FRAMES_EXTENSION = "https://github.com/hybroai/a2a-robots/extensions/frames/v1"


def _skill(skill_id: str, description: str, args: dict[str, Any]) -> dict[str, Any]:
    request = json.dumps({"skill": skill_id, "args": args})
    return {
        "id": skill_id,
        "name": skill_id,
        "description": f"{description} Request: {request} Response: {_EXAMPLE_RESULT % skill_id}",
        "tags": ["robot"],
        "examples": [request],
        "input_modes": [JSON, "text/plain"],
        "output_modes": [JSON, "text/plain"],
    }


_SKILL_SPECS: dict[Skill, dict[str, Any]] = {
    Skill.OBSERVE: _skill(
        "observe",
        "Read the pose, contact and held state of every hand. Always allowed. "
        "Optional frame selects any registered work frame from the agent card's frames extension.",
        {},
    ),
    Skill.MOVE_TO: _skill(
        "move_to",
        "Move a hand to a pose in the base frame or a registered work frame. "
        "frame, units and orientation are required; optional tool asserts or selects a "
        "registered tool frame (TCP). A move larger than the step limit, or a target outside "
        "the safe workspace, is refused before anything moves. Limits and frames are in the "
        "agent card's safety-limits and frames extensions.",
        {"hand": "right", "pose": _EXAMPLE_POSE},
    ),
    Skill.MOVE_PATH: _skill(
        "move_path",
        "Validate and execute a full sequence of Cartesian waypoints for a hand in the base "
        "frame or registered work frames. Every segment is checked for reach, singularities, "
        "configuration continuity, workspace, and collision before anything moves; "
        "blend_radius_m (>= 0), speed_scale (0 < s <= 1), and tool are optional.",
        {
            "hand": "right",
            "waypoints": [_EXAMPLE_POSE, _EXAMPLE_POSE_2],
            "blend_radius_m": 0.01,
            "speed_scale": 1.0,
        },
    ),
    Skill.OPEN: _skill("open", "Open a hand.", {"hand": "right"}),
    Skill.CLOSE: _skill(
        "close", "Close a hand; held reports whether it is holding something.", {"hand": "right"}
    ),
    Skill.STOP: _skill("stop", "Stop all motion now and freeze every hand. Always allowed.", {}),
}

SKILLS = list(_SKILL_SPECS.values())


def _instance_skill_spec(
    skill: Skill, frames: FrameCatalog, hands: frozenset[str]
) -> dict[str, Any]:
    """Copy a base skill spec and attach instance-valid frame/tool examples."""
    spec = dict(_SKILL_SPECS[skill])
    examples = list(spec["examples"])
    base_frame = frames.base_frame or "world"
    example_hand = "right" if "right" in hands else (sorted(hands)[0] if hands else "right")
    example_frame = frames.work_frames[0].name if frames.work_frames else base_frame
    tool_hand = example_hand
    example_tool = frames.active_tools.get(tool_hand)
    if example_tool is None:
        for h in sorted(frames.active_tools):
            tool_hand = h
            example_tool = frames.active_tools[h]
            break

    if skill is Skill.OBSERVE:
        examples.append(json.dumps({"skill": "observe", "args": {"frame": example_frame}}))
    elif skill is Skill.MOVE_TO and (frames.work_frames or example_tool is not None):
        pose_ex = {**_EXAMPLE_POSE, "frame": example_frame}
        args: dict[str, Any] = {"hand": tool_hand, "pose": pose_ex}
        if example_tool is not None:
            args["tool"] = example_tool
        examples.append(json.dumps({"skill": "move_to", "args": args}))
    elif skill is Skill.MOVE_PATH and (frames.work_frames or example_tool is not None):
        pose_ex = {**_EXAMPLE_POSE, "frame": example_frame}
        args = {"hand": tool_hand, "waypoints": [pose_ex]}
        if example_tool is not None:
            args["tool"] = example_tool
        examples.append(json.dumps({"skill": "move_path", "args": args}))

    spec["examples"] = examples
    return spec


def _limits_extension(limits: SafetyLimits, path_check: PathCheck) -> dict[str, Any]:
    """A data-only A2A extension that states the limits the robot enforces."""
    workspace = limits.workspace
    assert workspace is not None
    return {
        "uri": SAFETY_LIMITS_EXTENSION,
        "description": "Safety limits this robot enforces before anything moves.",
        "required": False,
        "params": {
            "source": limits.source,
            "path_check": path_check.value,
            "revision": limits.revision,
            "frame": workspace.frame,
            "workspace": workspace.to_dict(),
            "keep_out_zones": [z.to_dict() for z in limits.keep_out_zones],
            "safety_planes": [p.to_dict() for p in limits.safety_planes],
            "reduced_speed_zones": [z.to_dict() for z in limits.reduced_speed_zones],
            "max_step_m": limits.max_step_m,
            "max_step_rad": limits.max_step_rad,
            "max_speed_m_s": limits.max_speed_m_s,
            "max_speed_rad_s": limits.max_speed_rad_s,
            "max_path_length_m": limits.max_path_length_m,
            "max_waypoints": limits.max_waypoints,
            "skill_timeout_s": limits.skill_timeout_s,
            "stop_timeout_s": limits.stop_timeout_s,
        },
    }


def _frames_extension(frames: FrameCatalog, supports_tool_selection: bool) -> dict[str, Any]:
    """A data-only A2A extension that states the robot's work frames and tool frames (TCPs)."""
    return {
        "uri": FRAMES_EXTENSION,
        "description": (
            "Coordinate frames (work frames and per-hand tool frames / TCPs) known to this robot."
        ),
        "required": False,
        "params": frames.to_dict(supports_tool_selection=supports_tool_selection),
    }


class RobotAdapter(BaseA2AAdapter):
    """Accepts ``{"skill": ..., "args": {...}}`` as a JSON text part or a data part.

    Every reply carries the same result twice: as JSON text, for clients that
    only read text, and as an ``application/json`` data part.
    """

    def __init__(
        self,
        backend: RobotBackend,
        limits: SafetyLimits | None = None,
        *,
        frames: FrameCatalog | None = None,
        name: str = "Robot",
        description: str = "Task-level robot skills over A2A.",
        require_path_check: PathCheck = PathCheck.COLLISION,
    ) -> None:
        self.controller = RobotController(
            backend, limits, frames=frames, require_path_check=require_path_check
        )
        self._name = name
        self._description = description

    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs: Any):
        context = kwargs.get("context")
        payload = _request_payload(user_input, context)
        backend = self.controller.backend
        request = parse_request(
            payload,
            backend.hands,
            supported_skills=backend.supported_skills,
            gripper_hands=backend.gripper_hands,
        )
        try:
            result = await self.controller.run(request, getattr(context, "task_id", None))
        except SkillCancelled as e:
            # cancel() already stopped the robot; the task is reported canceled.
            raise CancelledByAdapterError(str(e)) from None
        data = struct_pb2.Value()
        json_format.ParseDict(result.to_dict(), data)
        return [Part(text=result.to_json()), Part(data=data, media_type=JSON)]

    async def cancel(self, context_id: str | None = None, **kwargs: Any) -> None:
        """Return once the robot has stopped and the hands are frozen. Raises
        ``StopError`` if it did not stop in time, so the task fails instead of
        being reported canceled."""
        context = kwargs.get("context")
        await self.controller.cancel(getattr(context, "task_id", None))

    async def close(self) -> None:
        await self.controller.aclose()

    def get_metadata(self) -> AdapterMetadata:
        backend = self.controller.backend
        supported = backend.supported_skills
        skills = [
            _instance_skill_spec(skill, self.controller.frames, backend.hands)
            for skill in _SKILL_SPECS
            if skill in supported
        ]
        return AdapterMetadata(
            name=self._name,
            description=self._description,
            skills=skills,
            extensions=[
                _limits_extension(self.controller.limits, backend.path_check),
                _frames_extension(self.controller.frames, backend.supports_tool_selection),
            ],
            input_modes=[JSON, "text/plain"],
            output_modes=[JSON, "text/plain"],
        )


def _request_payload(user_input: str, context: Any) -> Any:
    message = getattr(context, "message", None)
    data_parts = [p for p in getattr(message, "parts", []) if p.WhichOneof("content") == "data"]
    if len(data_parts) > 1:
        raise RequestError("send one skill request per message")
    if data_parts:
        return json_format.MessageToDict(data_parts[0].data)
    try:
        return json.loads(user_input)
    except json.JSONDecodeError:
        raise RequestError('send the request as JSON: {"skill": ..., "args": {...}}') from None


def serve_robot(
    adapter: RobotAdapter, *, host: str = "127.0.0.1", port: int = 9100, **kwargs: Any
) -> None:
    """Serve on loopback by default: anyone who can reach the server can move the robot."""
    serve_agent(adapter, host=host, port=port, **kwargs)
