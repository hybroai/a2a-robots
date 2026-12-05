"""In-memory robot for tests and examples. Moves in timed steps so stop,
cancel and timeouts can be exercised without hardware."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping, Sequence

from .backend import HandState, MotionOutcome, RobotBackend
from .frames import FrameCatalog
from .limits import ControllerLimits
from .planning import PathCheck
from .skills import FailureCode, Pose, SafetyState, Skill

_IDENTITY = (1.0, 0.0, 0.0, 0.0)


class FakeBackend(RobotBackend):
    def __init__(
        self,
        *,
        hands: Iterable[str] = ("left", "right"),
        frame: str = "world",
        steps: int = 10,
        step_time_s: float = 0.01,
        reachable_objects: Iterable[str] = (),
        slipping: Iterable[str] = (),
        supports_move_path: bool = True,
        path_check: PathCheck = PathCheck.NONE,
        controller_limits: ControllerLimits | None = None,
        controller_frames: FrameCatalog | None = None,
        supports_tool_selection: bool = False,
        safety_state: SafetyState | None = None,
        configuration: Mapping[str, str] | None = None,
    ) -> None:
        """``reachable_objects`` names hands with an object to grasp;
        ``slipping`` names hands whose grasp slips."""
        names = tuple(hands)
        self._hands = frozenset(names)
        self._steps = steps
        self._step_time_s = step_time_s
        self._reachable = frozenset(reachable_objects)
        self._slipping = frozenset(slipping)
        self._supports_move_path = supports_move_path
        self._path_check = path_check
        self._controller_limits = controller_limits
        self._controller_frames = controller_frames
        self._supports_tool_selection = supports_tool_selection
        self.current_safety_state = safety_state
        configs = dict(configuration or {})
        unknown_config_hands = set(configs) - self._hands
        if unknown_config_hands:
            raise ValueError(f"unknown hand(s) in configuration: {sorted(unknown_config_hands)}")
        self._active_tools: dict[str, str] = {}
        if controller_frames is not None:
            for hand in names:
                if hand in controller_frames.active_tools:
                    self._active_tools[hand] = controller_frames.active_tools[hand]
                elif len(controller_frames.tools.get(hand, ())) == 1:
                    self._active_tools[hand] = controller_frames.tools[hand][0].name
        self._lock = threading.Lock()
        self._state = {
            hand: HandState(
                Pose(frame, (0.3, 0.2 * (i - 0.5), 0.1), _IDENTITY),
                configuration=configs.get(hand),
                tool=self._active_tools.get(hand),
            )
            for i, hand in enumerate(names)
        }
        self.hold_calls = 0
        self.shut_down = False
        self.last_tool: str | None = None

    @property
    def hands(self) -> frozenset[str]:
        return self._hands

    @property
    def supported_skills(self) -> frozenset[Skill]:
        skills = {Skill.OBSERVE, Skill.MOVE_TO, Skill.OPEN, Skill.CLOSE, Skill.STOP}
        if self._supports_move_path:
            skills.add(Skill.MOVE_PATH)
        return frozenset(skills)

    @property
    def path_check(self) -> PathCheck:
        return self._path_check

    def controller_limits(self) -> ControllerLimits | None:
        return self._controller_limits

    def controller_frames(self) -> FrameCatalog | None:
        return self._controller_frames

    @property
    def supports_tool_selection(self) -> bool:
        return self._supports_tool_selection

    def safety_state(self) -> SafetyState | None:
        return self.current_safety_state

    def observe(self) -> dict[str, HandState]:
        with self._lock:
            return {
                h: HandState(s.pose, dict(s.contact), s.held, s.configuration, s.tool)
                for h, s in self._state.items()
            }

    def _activate_tool(self, hand: str, tool: str | None) -> None:
        if tool is None or self._controller_frames is None:
            return
        with self._lock:
            active = self._active_tools.get(hand)
            if active is not None and tool != active:
                self._state[hand].pose = self._controller_frames.convert_tool_pose(
                    hand, self._state[hand].pose, active, tool
                )
            self._active_tools[hand] = tool
            self._state[hand].tool = tool

    def move_to(
        self, hand: str, target: Pose, stop: threading.Event, *, tool: str | None = None
    ) -> MotionOutcome:
        self.last_tool = tool
        self._activate_tool(hand, tool)
        return self._move_segment(hand, target, stop, step_time_s=self._step_time_s)

    def move_path(
        self,
        hand: str,
        waypoints: Sequence[Pose],
        stop: threading.Event,
        *,
        blend_radius_m: float = 0.0,
        speed_scale: float = 1.0,
        tool: str | None = None,
    ) -> MotionOutcome:
        del blend_radius_m
        if not self._supports_move_path:
            raise NotImplementedError("move_path is disabled on this FakeBackend")
        if not waypoints:
            raise ValueError("waypoints must not be empty")
        self.last_tool = tool
        self._activate_tool(hand, tool)
        step_time_s = self._step_time_s / speed_scale
        for waypoint in waypoints:
            outcome = self._move_segment(hand, waypoint, stop, step_time_s=step_time_s)
            if outcome.failure_code is not None:
                return outcome
        return MotionOutcome()

    def _move_segment(
        self, hand: str, target: Pose, stop: threading.Event, *, step_time_s: float
    ) -> MotionOutcome:
        start = self._state[hand].pose
        for i in range(1, self._steps + 1):
            if not self._step(stop, step_time_s):
                return MotionOutcome(FailureCode.STOPPED, "stopped before reaching the target")
            t = i / self._steps
            position = tuple(
                a + (b - a) * t for a, b in zip(start.position, target.position, strict=True)
            )
            orientation = start.orientation if t < 1 else target.orientation
            with self._lock:
                self._state[hand].pose = Pose(target.frame, position, orientation)
        return MotionOutcome()

    def open(self, hand: str, stop: threading.Event) -> MotionOutcome:
        for _ in range(self._steps):
            if not self._step(stop):
                return MotionOutcome(FailureCode.STOPPED, "stopped while opening")
        with self._lock:
            self._state[hand].held = False
            self._state[hand].contact = {}
        return MotionOutcome()

    def close(self, hand: str, stop: threading.Event) -> MotionOutcome:
        for _ in range(self._steps):
            if not self._step(stop):
                return MotionOutcome(FailureCode.STOPPED, "stopped while closing")
        with self._lock:
            state = self._state[hand]
            if hand in self._reachable and hand not in self._slipping:
                state.held = True
                state.contact = {"thumb": 1.0, "index": 1.0}
                return MotionOutcome()
            state.held = False
            state.contact = {}
        if hand in self._slipping:
            return MotionOutcome(FailureCode.SLIPPED, "object slipped during the grasp")
        return MotionOutcome()

    def hold(self) -> None:
        with self._lock:
            self.hold_calls += 1

    def shutdown(self) -> None:
        self.shut_down = True

    def _step(self, stop: threading.Event, timeout: float | None = None) -> bool:
        """Wait one control step; False when stop was requested."""
        return not stop.wait(self._step_time_s if timeout is None else timeout)
