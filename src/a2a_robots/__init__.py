"""Expose robots as A2A agents with task-level skills and adapter-enforced safety limits."""

__version__ = "0.1.2"

from .adapter import SAFETY_LIMITS_EXTENSION, RobotAdapter, serve_robot
from .backend import HandState, MotionOutcome, RobotBackend
from .controller import RobotController, SkillCancelled, StopError
from .fake import FakeBackend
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
    "SAFETY_LIMITS_EXTENSION",
    "BoxZone",
    "ControllerLimits",
    "FailureCode",
    "FakeBackend",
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
    "Workspace",
    "__version__",
    "resolve_limits",
    "serve_robot",
]
