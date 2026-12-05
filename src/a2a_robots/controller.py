"""Runs skills on one robot: busy flag, preemption, timeouts, safety, results.

One controller owns one backend, so every chat served by the process shares
the same busy flag and two chats cannot move the same robot at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import threading

from a2a_adapter import UserFacingError

from .backend import MotionOutcome, RobotBackend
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


class RobotController:
    def __init__(
        self,
        backend: RobotBackend,
        limits: SafetyLimits | None = None,
        *,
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

        self.backend = backend
        self.limits = resolved
        self.require_path_check = require_path_check
        self.backend.configure_limits(self.limits)

        self._stop = threading.Event()
        self._busy_task: str | None = None
        self._stopping = 0
        self._worker: asyncio.Future[MotionOutcome] | None = None
        self._cancelled: set[str] = set()
        # Target of each hand's last successful move. A backend stops within its
        # settle tolerance, so the next step is measured from here instead of
        # the observed pose. Cleared by anything that may leave the hand elsewhere.
        self._commanded: dict[str, Pose] = {}

    async def run(self, request: SkillRequest, task_id: str | None) -> SkillResult:
        if request.skill not in self.backend.supported_skills:
            raise RequestError(f"skill {request.skill.value!r} is not supported by this robot")
        if request.skill is Skill.OBSERVE:
            return await self._result(request.skill)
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

    async def _run_motion(self, request: SkillRequest, task_id: str | None) -> SkillResult:
        workspace = self.limits.workspace
        assert workspace is not None
        if request.skill in (Skill.OPEN, Skill.CLOSE) and (
            request.hand not in self.backend.gripper_hands
        ):
            raise RequestError(f"hand {request.hand!r} has no gripper")
        if request.pose is not None and request.pose.frame != workspace.frame:
            raise RequestError(f'pose.frame must be "{workspace.frame}"')
        if request.waypoints is not None:
            for index, waypoint in enumerate(request.waypoints):
                if waypoint.frame != workspace.frame:
                    raise RequestError(f'waypoints[{index}].frame must be "{workspace.frame}"')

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
                # static config hash; treat missing limits_revision as "not
                # reporting", not as drift.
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

            if request.skill is Skill.MOVE_TO:
                assert request.hand is not None and request.pose is not None
                states = await asyncio.to_thread(self.backend.observe)
                current = self._commanded.get(request.hand, states[request.hand].pose)
                refusal = self.limits.check_move(current, request.pose)
                if refusal is not None:
                    return await self._result(request.skill, *refusal, limits=True)
                call = functools.partial(
                    self.backend.move_to, request.hand, request.pose, self._stop
                )
            elif request.skill is Skill.MOVE_PATH:
                assert request.hand is not None and request.waypoints is not None
                states = await asyncio.to_thread(self.backend.observe)
                current = self._commanded.get(request.hand, states[request.hand].pose)
                refusal = self.limits.check_path(current, request.waypoints)
                if refusal is not None:
                    return await self._result(
                        request.skill, *refusal, limits=True, path_limits=True
                    )
                call = functools.partial(
                    self.backend.move_path,
                    request.hand,
                    request.waypoints,
                    self._stop,
                    blend_radius_m=request.blend_radius_m,
                    speed_scale=request.speed_scale,
                )
            elif request.skill is Skill.OPEN:
                assert request.hand is not None
                call = functools.partial(self.backend.open, request.hand, self._stop)
            else:
                assert request.hand is not None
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
                if request.skill is Skill.MOVE_TO and request.pose is not None:
                    self._commanded[request.hand] = request.pose
                elif request.skill is Skill.MOVE_PATH and request.waypoints is not None:
                    self._commanded[request.hand] = request.waypoints[-1]
            return await self._result(request.skill, outcome.failure_code, outcome.detail)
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
    ) -> SkillResult:
        states = await asyncio.to_thread(self.backend.observe)
        safety = await asyncio.to_thread(self.backend.safety_state)
        limits_dict = self.limits.as_dict(path=path_limits) if limits else None
        if limits_dict == {}:
            limits_dict = None
        configurations = {
            hand: s.configuration for hand, s in states.items() if s.configuration is not None
        }
        return SkillResult(
            skill=skill,
            success=failure_code is None,
            failure_code=failure_code,
            detail=detail,
            final_pose={hand: s.pose.to_dict() for hand, s in states.items()},
            contact={hand: dict(s.contact) for hand, s in states.items()},
            held={hand: s.held for hand, s in states.items()},
            configuration=configurations or None,
            limits=limits_dict,
            safety=safety.to_dict() if safety is not None else None,
        )
