"""Expose robots as A2A agents with task-level skills and adapter-enforced safety limits."""

__version__ = "0.2.0"

from .adapter import FRAMES_EXTENSION, SAFETY_LIMITS_EXTENSION, RobotAdapter, serve_robot
from .backend import HandState, MotionOutcome, RobotBackend
from .controller import RobotController, SkillCancelled, StopError
from .fake import FakeBackend
from .frames import FrameCatalog, ToolFrame, WorkFrame, resolve_frames
from .limits import (
    BoxZone,
    ControllerLimits,
    SafetyLimits,
    SafetyPlane,
    Workspace,
    resolve_limits,
)
from .planning import PathCheck
from .skills import (
    FailureCode,
    Pose,
    RequestError,
    SafetyMode,
    SafetyState,
    Skill,
    SkillRequest,
    SkillResult,
)

__all__ = [
    "FRAMES_EXTENSION",
    "SAFETY_LIMITS_EXTENSION",
    "BoxZone",
    "ControllerLimits",
    "FailureCode",
    "FakeBackend",
    "FrameCatalog",
    "HandState",
    "MotionOutcome",
    "PathCheck",
    "Pose",
    "RequestError",
    "RobotAdapter",
    "RobotBackend",
    "RobotController",
    "SafetyLimits",
    "SafetyMode",
    "SafetyPlane",
    "SafetyState",
    "Skill",
    "SkillCancelled",
    "SkillRequest",
    "SkillResult",
    "StopError",
    "ToolFrame",
    "WorkFrame",
    "Workspace",
    "__version__",
    "resolve_frames",
    "resolve_limits",
    "serve_robot",
]
