"""Runs skills on one robot: busy flag, preemption, timeouts, safety, results.

One controller owns one backend, so every chat served by the process shares
the same busy flag and two chats cannot move the same robot at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import threading
from collections.abc import Mapping

from a2a_adapter import UserFacingError

from .backend import HandState, MotionOutcome, RobotBackend
from .frames import FrameCatalog, resolve_frames
from .limits import SafetyLimits, resolve_limits
from .planning import PathCheck
from .skills import (
    BLOCKING_SAFETY_MODES,
    FailureCode,
    Pose,
    RequestError,
    Skill,
    SkillRequest,
    SkillResult,
)

logger = logging.getLogger(__name__)


class StopError(UserFacingError):
    """The backend did not stop in time, so the robot may still be moving."""


class SkillCancelled(Exception):
    """The motion was stopped by ``cancel`` for its own task."""


def _check_accepts_tool(method: object, name: str) -> None:
    params = inspect.signature(method).parameters  # type: ignore[arg-type]
    tool_param = params.get("tool")
    accepts_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not accepts_kw and (
        tool_param is None or tool_param.kind is inspect.Parameter.POSITIONAL_ONLY
    ):
        raise ValueError(
            f"{name} must accept keyword argument 'tool' when supports_tool_selection=True"
        )


class RobotController:
    def __init__(
        self,
        backend: RobotBackend,
        limits: SafetyLimits | None = None,
        *,
        frames: FrameCatalog | None = None,
        require_path_check: PathCheck = PathCheck.COLLISION,
    ) -> None:
        supported = backend.supported_skills
        if Skill.OBSERVE not in supported or Skill.STOP not in supported:
            raise ValueError("backend.supported_skills must include OBSERVE and STOP")
        if not (backend.gripper_hands <= backend.hands):
            raise ValueError("backend.gripper_hands must be a subset of backend.hands")
        if not isinstance(backend.path_check, PathCheck):
            raise ValueError(f"backend.path_check must be a PathCheck, got {backend.path_check!r}")
        if not isinstance(require_path_check, PathCheck):
            raise ValueError(f"require_path_check must be a PathCheck, got {require_path_check!r}")
        if not backend.path_check.satisfies(require_path_check):
            raise ValueError(
                f"{type(backend).__name__} reports path_check={backend.path_check.value!r}, "
                f"which does not satisfy require_path_check={require_path_check.value!r}; "
                "plug in a collision-checking planner or pass "
                f"require_path_check=PathCheck.{backend.path_check.name} explicitly for "
                "simulation or bring-up"
            )

        resolved = resolve_limits(
            backend.controller_limits(),
            limits,
            unbounded_steps_default=(
                backend.path_check is PathCheck.COLLISION and Skill.MOVE_PATH in supported
            ),
        )
        if require_path_check is not PathCheck.NONE:
            if (
                resolved.max_step_m is None or resolved.max_step_rad is None
            ) and backend.path_check is not PathCheck.COLLISION:
                raise ValueError(
                    "unbounded max_step_m / max_step_rad requires PathCheck.COLLISION "
                    "(or require_path_check=PathCheck.NONE)"
                )
            if Skill.MOVE_PATH in supported and backend.path_check is not PathCheck.COLLISION:
                raise ValueError(
                    "move_path requires PathCheck.COLLISION (or require_path_check=PathCheck.NONE)"
                )

        assert resolved.workspace is not None
        if backend.supports_tool_selection:
            _check_accepts_tool(backend.move_to, f"{type(backend).__name__}.move_to")
            if Skill.MOVE_PATH in supported:
                _check_accepts_tool(backend.move_path, f"{type(backend).__name__}.move_path")
        ctrl_frames = backend.controller_frames()
        resolved_frames = resolve_frames(
            ctrl_frames,
            frames,
            base_frame=resolved.workspace.frame,
            hands=backend.hands,
            supports_tool_selection=backend.supports_tool_selection,
        )

        self.backend = backend
        self.limits = resolved
        self.frames = resolved_frames
        # Drift detection compares live SafetyState.frames_revision only against
        # the controller's own startup revision (never an adapter-only revision).
        self._controller_frames_revision = ctrl_frames.revision if ctrl_frames is not None else None
        self.require_path_check = require_path_check
        self.backend.configure_limits(self.limits)
        self.backend.configure_frames(self.frames)

        self._stop = threading.Event()
        self._busy_task: str | None = None
        self._stopping = 0
        self._worker: asyncio.Future[MotionOutcome] | None = None
        self._cancelled: set[str] = set()
        # (tool_name, target_pose_in_base_frame) of each hand's last successful move.
        # A backend stops within its settle tolerance, so the next step is measured
        # from here instead of the observed pose. Cleared by anything that may leave
        # the hand elsewhere.
        self._commanded: dict[str, tuple[str | None, Pose]] = {}

    async def run(self, request: SkillRequest, task_id: str | None) -> SkillResult:
        if request.skill not in self.backend.supported_skills:
            raise RequestError(f"skill {request.skill.value!r} is not supported by this robot")
        if request.skill is Skill.OBSERVE:
            if request.frame is not None:
                self._validate_work_frame(request.frame, "frame")
            return await self._result(request.skill, frame=request.frame)
        if request.skill is Skill.STOP:
            await self.stop()
            return await self._result(request.skill)
        return await self._run_motion(request, task_id)

    async def stop(self) -> None:
        """Stop any motion now and freeze every hand where it is.

        No motion can start until the hands are frozen, including in the gap
        after a stopped motion releases the busy flag and before ``hold`` ends.
        Raises ``StopError`` if the motion does not stop within
        ``stop_timeout_s``; the hands are still told to hold.
        """
        self._stopping += 1
        try:
            self._stop.set()
            stopped = await self._wait_for_worker()
            await asyncio.to_thread(self.backend.hold)
            self._commanded.clear()
        finally:
            self._stopping -= 1
        if not stopped:
            raise StopError(
                f"the robot did not stop within {self.limits.stop_timeout_s} s; "
                "it may still be moving"
            )

    async def cancel(self, task_id: str | None) -> None:
        """Stop the motion started by ``task_id``, if it is the one running, and
        return once the hands are frozen. That run then raises ``SkillCancelled``.
        Raises ``StopError`` if the robot did not stop in time."""
        # A run without a task id is stored as "", so None matches it here.
        key = task_id or ""
        if key != self._busy_task:
            return
        self._cancelled.add(key)  # before the await, so the run sees it
        await self.stop()

    async def aclose(self) -> None:
        try:
            await self.stop()
        finally:
            await asyncio.to_thread(self.backend.shutdown)

    def _validate_work_frame(self, frame_name: str, label: str) -> None:
        known = self.frames.known_work_frames()
        if frame_name not in known:
            if len(known) == 1:
                raise RequestError(f'{label} must be "{self.frames.base_frame}"')
            raise RequestError(
                f"{label} {frame_name!r} is unknown; expected one of {sorted(known)}"
            )

    def _resolve_tool(
        self,
        hand: str,
        requested_tool: str | None,
        states: Mapping[str, HandState] | None = None,
    ) -> str | None:
        # When supports_tool_selection=False, tool_names(hand) has at most one
        # startup-configured TCP, so requested_tool asserts that tool name
        # without forwarding tool= to the backend.
        hand_tools = self.frames.tool_names(hand)
        if requested_tool is not None:
            if not hand_tools:
                raise RequestError(f"hand {hand!r} has no configured tool frames")
            if requested_tool not in hand_tools:
                raise RequestError(
                    f"unknown tool {requested_tool!r} for hand {hand!r}; "
                    f"expected one of {sorted(hand_tools)}"
                )
            return requested_tool
        if states is not None and hand in states and states[hand].tool is not None:
            return states[hand].tool
        return self.frames.active_tools.get(hand)

    def _current_pose_for_tool(
        self, hand: str, states: Mapping[str, HandState], target_tool: str | None
    ) -> Pose:
        if hand in self._commanded:
            cmd_tool, cmd_pose = self._commanded[hand]
            if cmd_tool is not None and target_tool is not None and cmd_tool != target_tool:
                return self.frames.convert_tool_pose(hand, cmd_pose, cmd_tool, target_tool)
            return cmd_pose
        state = states[hand]
        obs_tool = state.tool or self.frames.active_tools.get(hand)
        if obs_tool is not None and target_tool is not None and obs_tool != target_tool:
            return self.frames.convert_tool_pose(hand, state.pose, obs_tool, target_tool)
        return state.pose

    async def _run_motion(self, request: SkillRequest, task_id: str | None) -> SkillResult:
        assert request.hand is not None
        if request.skill in (Skill.OPEN, Skill.CLOSE) and (
            request.hand not in self.backend.gripper_hands
        ):
            raise RequestError(f"hand {request.hand!r} has no gripper")
        resolved_tool: str | None = None
        if request.skill in (Skill.MOVE_TO, Skill.MOVE_PATH):
            resolved_tool = self._resolve_tool(request.hand, request.tool)
        if request.pose is not None:
            self._validate_work_frame(request.pose.frame, "pose.frame")
        if request.waypoints is not None:
            for index, waypoint in enumerate(request.waypoints):
                self._validate_work_frame(waypoint.frame, f"waypoints[{index}].frame")

        # No await between this check and claiming the flag, so it is atomic on the loop.
        if self._stopping:
            return await self._result(request.skill, FailureCode.BUSY, "the robot is stopping")
        if self._busy_task is not None:
            return await self._result(
                request.skill, FailureCode.BUSY, "another skill is running on this robot"
            )
        if self._worker is not None and not self._worker.done():
            return await self._result(
                request.skill, FailureCode.BUSY, "the last motion has not stopped"
            )
        key = self._busy_task = task_id or ""
        self._stop.clear()
        try:
            safety = await asyncio.to_thread(self.backend.safety_state)
            if safety is not None:
                if safety.mode in BLOCKING_SAFETY_MODES:
                    detail = safety.detail or f"robot safety state is {safety.mode.value}"
                    return await self._result(request.skill, FailureCode.SAFETY_STOPPED, detail)
                # Only compare when the live state reports a revision. A backend
                # may expose SafetyState for e-stop/mode without echoing the
                # static config hash; treat missing limits_revision / frames_revision
                # as "not reporting", not as drift.
                if (
                    self.limits.revision is not None
                    and safety.limits_revision is not None
                    and safety.limits_revision != self.limits.revision
                ):
                    return await self._result(
                        request.skill,
                        FailureCode.SAFETY_STOPPED,
                        "controller safety configuration changed since startup; restart adapter",
                    )
                if (
                    self._controller_frames_revision is not None
                    and safety.frames_revision is not None
                    and safety.frames_revision != self._controller_frames_revision
                ):
                    return await self._result(
                        request.skill,
                        FailureCode.SAFETY_STOPPED,
                        "controller frame configuration changed since startup; restart adapter",
                    )

            target_base: Pose | None = None
            waypoints_base: tuple[Pose, ...] | None = None
            tool_by_hand: dict[str, str] | None = None
            if request.skill is Skill.MOVE_TO:
                assert request.pose is not None
                target_base = self.frames.to_base(request.pose)
                states = await asyncio.to_thread(self.backend.observe)
                resolved_tool = self._resolve_tool(request.hand, request.tool, states)
                if resolved_tool is not None:
                    tool_by_hand = {request.hand: resolved_tool}
                current = self._current_pose_for_tool(request.hand, states, resolved_tool)
                refusal = self.limits.check_move(current, target_base)
                if refusal is not None:
                    return await self._result(
                        request.skill, *refusal, limits=True, tool_by_hand=tool_by_hand
                    )
                if self.backend.supports_tool_selection:
                    call = functools.partial(
                        self.backend.move_to,
                        request.hand,
                        target_base,
                        self._stop,
                        tool=resolved_tool,
                    )
                else:
                    call = functools.partial(
                        self.backend.move_to, request.hand, target_base, self._stop
                    )
            elif request.skill is Skill.MOVE_PATH:
                assert request.waypoints is not None
                waypoints_base = tuple(self.frames.to_base(wp) for wp in request.waypoints)
                states = await asyncio.to_thread(self.backend.observe)
                resolved_tool = self._resolve_tool(request.hand, request.tool, states)
                if resolved_tool is not None:
                    tool_by_hand = {request.hand: resolved_tool}
                current = self._current_pose_for_tool(request.hand, states, resolved_tool)
                refusal = self.limits.check_path(current, waypoints_base)
                if refusal is not None:
                    return await self._result(
                        request.skill,
                        *refusal,
                        limits=True,
                        path_limits=True,
                        tool_by_hand=tool_by_hand,
                    )
                if self.backend.supports_tool_selection:
                    call = functools.partial(
                        self.backend.move_path,
                        request.hand,
                        waypoints_base,
                        self._stop,
                        blend_radius_m=request.blend_radius_m,
                        speed_scale=request.speed_scale,
                        tool=resolved_tool,
                    )
                else:
                    call = functools.partial(
                        self.backend.move_path,
                        request.hand,
                        waypoints_base,
                        self._stop,
                        blend_radius_m=request.blend_radius_m,
                        speed_scale=request.speed_scale,
                    )
            elif request.skill is Skill.OPEN:
                call = functools.partial(self.backend.open, request.hand, self._stop)
            else:
                call = functools.partial(self.backend.close, request.hand, self._stop)

            self._commanded.pop(request.hand, None)
            try:
                outcome = await self._run_worker(call)
            except StopError:
                if key not in self._cancelled:
                    raise
                # A timeout during a cancel; cancel() reports the failed stop.
            if key in self._cancelled:
                await self._motion_ended()
                raise SkillCancelled(f"{request.skill} was cancelled")
            if outcome.failure_code is FailureCode.NOT_SETTLED:
                # Freeze at measured state so real actuators stop pushing into unmodeled contact.
                await asyncio.to_thread(self.backend.hold)
            if outcome.failure_code is None and not self._stop.is_set():
                if request.skill is Skill.MOVE_TO and target_base is not None:
                    self._commanded[request.hand] = (resolved_tool, target_base)
                elif request.skill is Skill.MOVE_PATH and waypoints_base is not None:
                    self._commanded[request.hand] = (resolved_tool, waypoints_base[-1])
            return await self._result(
                request.skill,
                outcome.failure_code,
                outcome.detail,
                tool_by_hand=tool_by_hand,
            )
        finally:
            self._busy_task = None
            self._cancelled.discard(key)

    async def _run_worker(self, call: functools.partial[MotionOutcome]) -> MotionOutcome:
        self._worker = asyncio.ensure_future(asyncio.to_thread(call))
        try:
            return await asyncio.wait_for(asyncio.shield(self._worker), self.limits.skill_timeout_s)
        except TimeoutError:
            await self.stop()
            return MotionOutcome(
                FailureCode.TIMEOUT, f"skill exceeded {self.limits.skill_timeout_s} s"
            )
        except asyncio.CancelledError:
            # tasks/cancel cancels this coroutine, not the thread: stop the hand too.
            # A stop that times out is reported by cancel(), not here.
            with contextlib.suppress(StopError):
                await asyncio.shield(self.stop())
            raise
        except Exception:
            # The backend failed mid-motion: freeze the hands before reporting it.
            try:
                await self.stop()
            except Exception:
                logger.exception("Could not freeze the robot after a backend error")
            raise

    async def _motion_ended(self) -> None:
        """Wait, without a bound, for the motion thread to end.

        When ``cancel`` fails, a2a-adapter reports the task canceled if the run
        has already ended, so a cancelled run must not end before the robot
        stops. The executor waits a bounded time and then fails the task, and
        cancelling this wait ends the run.
        """
        worker = self._worker
        if worker is not None:
            with contextlib.suppress(Exception):
                await asyncio.shield(worker)

    async def _wait_for_worker(self) -> bool:
        """Wait for the motion thread to end; False if it is still running."""
        worker = self._worker
        if worker is None or worker.done():
            return True
        try:
            await asyncio.wait_for(asyncio.shield(worker), self.limits.stop_timeout_s)
        except TimeoutError:
            return False
        except Exception:
            pass  # the motion's own error is reported by its run
        return True

    async def _result(
        self,
        skill: Skill,
        failure_code: FailureCode | None = None,
        detail: str | None = None,
        *,
        limits: bool = False,
        path_limits: bool = False,
        frame: str | None = None,
        tool_by_hand: Mapping[str, str] | None = None,
    ) -> SkillResult:
        states = await asyncio.to_thread(self.backend.observe)
        safety = await asyncio.to_thread(self.backend.safety_state)
        limits_dict = self.limits.as_dict(path=path_limits) if limits else None
        if limits_dict == {}:
            limits_dict = None
        final_pose: dict[str, dict[str, object]] = {}
        tools_reported: dict[str, str] = {}
        for hand, state in states.items():
            pose = state.pose
            hand_tool = state.tool or self.frames.active_tools.get(hand)
            if tool_by_hand and hand in tool_by_hand:
                req_tool = tool_by_hand[hand]
                if (
                    hand_tool is not None
                    and req_tool != hand_tool
                    and req_tool in self.frames.tool_names(hand)
                    and hand_tool in self.frames.tool_names(hand)
                ):
                    pose = self.frames.convert_tool_pose(hand, pose, hand_tool, req_tool)
                    hand_tool = req_tool
            if frame is not None:
                pose = self.frames.from_base(pose, frame)
            final_pose[hand] = pose.to_dict()
            if hand_tool is not None:
                tools_reported[hand] = hand_tool
        configurations = {
            hand: s.configuration for hand, s in states.items() if s.configuration is not None
        }
        return SkillResult(
            skill=skill,
            success=failure_code is None,
            failure_code=failure_code,
            detail=detail,
            final_pose=final_pose,
            contact={hand: dict(s.contact) for hand, s in states.items()},
            held={hand: s.held for hand, s in states.items()},
            tool=tools_reported or None,
            configuration=configurations or None,
            limits=limits_dict,
            safety=safety.to_dict() if safety is not None else None,
        )
