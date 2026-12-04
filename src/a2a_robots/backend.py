"""The interface a robot implements to be driven by ``RobotAdapter``.

Backend methods are synchronous and run in a worker thread, because simulator
steps and vendor SDK calls block. Cancelling the asyncio task cannot interrupt
them, so every motion method must poll ``stop`` at each control step (or
controller status poll) and return promptly once it is set, leaving the hand
where it is.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from .frames import FrameCatalog
from .limits import ControllerLimits, SafetyLimits
from .planning import PathCheck
from .skills import FailureCode, Pose, SafetyState, Skill


@dataclass(slots=True)
class HandState:
    pose: Pose
    contact: dict[str, float] = field(default_factory=dict)
    held: bool = False
    configuration: str | None = None
    tool: str | None = None


@dataclass(frozen=True, slots=True)
class MotionOutcome:
    """What a motion call did. ``failure_code`` is None on success."""

    failure_code: FailureCode | None = None
    detail: str | None = None


class RobotBackend(ABC):
    @property
    @abstractmethod
    def hands(self) -> frozenset[str]: ...

    @property
    def supported_skills(self) -> frozenset[Skill]:
        """Skills this backend supports. Always includes ``OBSERVE`` and ``STOP``."""
        return frozenset({Skill.OBSERVE, Skill.MOVE_TO, Skill.OPEN, Skill.CLOSE, Skill.STOP})

    @property
    def gripper_hands(self) -> frozenset[str]:
        """Subset of ``hands`` equipped with a gripper for ``open``/``close``."""
        if Skill.OPEN in self.supported_skills or Skill.CLOSE in self.supported_skills:
            return self.hands
        return frozenset()

    @property
    def path_check(self) -> PathCheck:
        """Swept-path verification guarantee enforced before motion."""
        return PathCheck.NONE

    def controller_limits(self) -> ControllerLimits | None:
        """Read static physical safety limits from the robot controller, if available."""
        return None

    def controller_frames(self) -> FrameCatalog | None:
        """Read calibrated work frames and per-hand tool frames (TCPs) from the backend."""
        return None

    @property
    def supports_tool_selection(self) -> bool:
        """True when ``move_to`` and ``move_path`` accept keyword-only ``tool: str | None``.

        Required when any hand declares more than one ``ToolFrame``.
        """
        return False

    def safety_state(self) -> SafetyState | None:
        """Read live safety status (e-stop, protective stop, reduced speed), if available."""
        return None

    def configure_limits(self, limits: SafetyLimits) -> None:
        """Receive the resolved effective limits once at controller startup."""
        return None

    def configure_frames(self, frames: FrameCatalog) -> None:
        """Receive the resolved frame catalog once at controller startup."""
        return None

    @abstractmethod
    def observe(self) -> dict[str, HandState]:
        """Current state of every hand. Must be safe to call during motion."""

    @abstractmethod
    def move_to(self, hand: str, target: Pose, stop: threading.Event) -> MotionOutcome:
        """Validate reach, singularity, configuration continuity, and path safety, then move."""

    def move_path(
        self,
        hand: str,
        waypoints: Sequence[Pose],
        stop: threading.Event,
        *,
        blend_radius_m: float = 0.0,
        speed_scale: float = 1.0,
    ) -> MotionOutcome:
        """Validate and execute a full waypoint path. Override when supporting ``MOVE_PATH``.

        Must pre-validate reach, joint limits, singularity avoidance, configuration
        continuity, workspace/zones, and collisions across every segment before moving.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support move_path")

    @abstractmethod
    def open(self, hand: str, stop: threading.Event) -> MotionOutcome: ...

    @abstractmethod
    def close(self, hand: str, stop: threading.Event) -> MotionOutcome: ...

    @abstractmethod
    def hold(self) -> None:
        """Freeze every hand at its current pose."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release the robot or simulator. Called once, after motion has stopped."""
