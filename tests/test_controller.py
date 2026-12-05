import asyncio
import threading

import pytest
from helpers import make_limits, pose

from a2a_robots import (
    BoxZone,
    ControllerLimits,
    FailureCode,
    FakeBackend,
    FrameCatalog,
    MotionOutcome,
    PathCheck,
    Pose,
    RequestError,
    RobotController,
    SafetyMode,
    SafetyPlane,
    SafetyState,
    Skill,
    SkillCancelled,
    StopError,
    ToolFrame,
    WorkFrame,
    Workspace,
)
from a2a_robots.skills import parse_request

HANDS = frozenset({"left", "right"})


def make_controller(backend=None, limits=None, *, require_path_check=PathCheck.NONE):
    return RobotController(
        backend or FakeBackend(),
        limits if limits is not None else make_limits(),
        require_path_check=require_path_check,
    )


def req(skill: str, **args):
    return parse_request({"skill": skill, "args": args}, HANDS)


def right_position(backend: FakeBackend):
    return backend.observe()["right"].pose.position


class BlockingHoldBackend(FakeBackend):
    """``hold`` blocks until the test releases it, like a slow real freeze."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hold_started = threading.Event()
        self.release_hold = threading.Event()

    def hold(self) -> None:
        self.hold_started.set()
        self.release_hold.wait(5)
        super().hold()


class IgnoresStopBackend(FakeBackend):
    """Keeps moving after stop until the test releases it, like a stuck SDK call."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.release = threading.Event()

    def open(self, hand, stop):
        self.release.wait(5)
        return super().open(hand, threading.Event())


class FailingMoveBackend(FakeBackend):
    def open(self, hand, stop):
        raise RuntimeError("motor fault")


async def test_observe_reports_every_hand_in_the_result_schema(controller):
    result = (await controller.run(req("observe"), "t1")).to_dict()
    assert result["success"] is True
    assert result["failure_code"] is None
    assert set(result["final_pose"]) == {"left", "right"}
    assert result["final_pose"]["right"]["units"] == "m"
    assert result["held"] == {"left": False, "right": False}
    assert "limits" not in result


async def test_move_within_limits_reaches_the_target(controller, backend):
    result = await controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.13)), "t1")
    assert result.success
    assert right_position(backend) == pytest.approx((0.3, 0.1, 0.13))


async def test_oversized_move_is_refused_before_anything_moves(controller, backend):
    before = right_position(backend)
    result = await controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.3)), "t1")
    assert not result.success
    assert result.failure_code is FailureCode.STEP_TOO_LARGE
    assert result.limits == {"max_step_m": 0.05, "max_step_rad": 0.1}
    assert right_position(backend) == before


async def test_oversized_rotation_is_refused(controller):
    quarter_turn = (0.7071068, 0.7071068, 0, 0)
    result = await controller.run(
        req("move_to", hand="right", pose=pose(0.3, 0.1, 0.1, quarter_turn)), "t1"
    )
    assert result.failure_code is FailureCode.STEP_TOO_LARGE


async def test_target_outside_workspace_is_refused():
    controller = make_controller(FakeBackend(), make_limits(max_step_m=10))
    result = await controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.9)), "t1")
    assert result.failure_code is FailureCode.OUT_OF_WORKSPACE


async def test_wrong_frame_is_a_request_error(controller):
    with pytest.raises(RequestError, match='frame must be "world"'):
        await controller.run(
            req("move_to", hand="right", pose=pose(0.3, 0.1, 0.1, frame="tool")), "t1"
        )


async def test_second_motion_fails_fast_with_busy_while_observe_still_works():
    backend = FakeBackend(steps=50, step_time_s=0.01)
    controller = make_controller(backend, make_limits())
    first = asyncio.create_task(controller.run(req("open", hand="left"), "t1"))
    await asyncio.sleep(0.05)

    busy = await asyncio.wait_for(controller.run(req("close", hand="right"), "t2"), 0.2)
    observed = await asyncio.wait_for(controller.run(req("observe"), "t3"), 0.2)

    assert busy.failure_code is FailureCode.BUSY
    assert observed.success
    assert (await first).success


async def test_stop_preempts_a_running_move_and_freezes_the_pose():
    backend = FakeBackend(steps=100, step_time_s=0.01)
    controller = make_controller(backend, make_limits())
    move = asyncio.create_task(
        controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.14)), "t1")
    )
    await asyncio.sleep(0.1)

    stopped = await asyncio.wait_for(controller.run(req("stop"), "t2"), 0.5)
    moved = await move

    assert stopped.success
    assert moved.failure_code is FailureCode.STOPPED
    assert 0.1 < right_position(backend)[2] < 0.14
    assert backend.hold_calls == 1
    # The robot is free again after a stop.
    assert (await controller.run(req("observe"), "t3")).success
    assert (await controller.run(req("open", hand="right"), "t4")).success


async def test_timeout_stops_the_hand_instead_of_leaving_it_moving():
    backend = FakeBackend(steps=1000, step_time_s=0.01)
    controller = make_controller(backend, make_limits(skill_timeout_s=0.1))
    result = await controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.14)), "t1")
    z = right_position(backend)[2]
    await asyncio.sleep(0.05)

    assert result.failure_code is FailureCode.TIMEOUT
    assert right_position(backend)[2] == z
    assert backend.hold_calls == 1


async def test_cancel_returns_once_the_hands_are_frozen():
    backend = FakeBackend(steps=100, step_time_s=0.01)
    controller = make_controller(backend, make_limits())
    move = asyncio.create_task(
        controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.14)), "t1")
    )
    await asyncio.sleep(0.05)

    await controller.cancel("t1")
    assert backend.hold_calls == 1
    z = right_position(backend)[2]
    with pytest.raises(SkillCancelled):
        await move
    await asyncio.sleep(0.05)

    assert right_position(backend)[2] == z
    assert (await controller.run(req("open", hand="right"), "t2")).success


async def test_cancelling_the_task_before_cancel_still_stops_the_backend_thread():
    """Some a2a-sdk versions cancel the running coroutine before calling cancel()."""
    backend = FakeBackend(steps=100, step_time_s=0.01)
    controller = make_controller(backend, make_limits())
    move = asyncio.create_task(
        controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.14)), "t1")
    )
    await asyncio.sleep(0.05)
    move.cancel()
    await controller.cancel("t1")
    with pytest.raises(asyncio.CancelledError):
        await move
    z = right_position(backend)[2]
    await asyncio.sleep(0.05)

    assert right_position(backend)[2] == z
    assert backend.hold_calls >= 1
    assert (await controller.run(req("open", hand="right"), "t2")).success


async def test_a_stop_the_backend_ignores_is_reported_and_blocks_new_motion():
    backend = IgnoresStopBackend()
    controller = make_controller(backend, make_limits(stop_timeout_s=0.05))
    move = asyncio.create_task(controller.run(req("open", hand="right"), "t1"))
    await asyncio.sleep(0.02)

    with pytest.raises(StopError, match="did not stop within 0.05 s"):
        await controller.run(req("stop"), "t2")
    assert backend.hold_calls == 1  # the hands are still told to hold
    busy = await controller.run(req("close", hand="left"), "t3")
    assert busy.failure_code is FailureCode.BUSY

    backend.release.set()
    await move
    assert (await controller.run(req("close", hand="left"), "t4")).success


async def test_a_cancel_the_backend_ignores_raises_stop_error():
    backend = IgnoresStopBackend()
    controller = make_controller(backend, make_limits(stop_timeout_s=0.05))
    move = asyncio.create_task(controller.run(req("open", hand="right"), "t1"))
    await asyncio.sleep(0.02)

    with pytest.raises(StopError):
        await controller.cancel("t1")
    backend.release.set()
    with pytest.raises(SkillCancelled):
        await move


async def test_a_cancelled_run_ends_only_after_the_motion_does():
    """a2a-adapter reports a failed cancel as canceled once the run has ended,
    so the run must outlast the motion, even past the skill timeout."""
    backend = IgnoresStopBackend()
    limits = make_limits(skill_timeout_s=0.1, stop_timeout_s=0.05)
    controller = make_controller(backend, limits)
    move = asyncio.create_task(controller.run(req("open", hand="right"), "t1"))
    await asyncio.sleep(0.02)

    with pytest.raises(StopError):
        await controller.cancel("t1")
    await asyncio.sleep(0.3)
    assert not move.done()

    backend.release.set()
    with pytest.raises(SkillCancelled):
        await asyncio.wait_for(move, 1)


async def test_a_timeout_the_backend_ignores_fails_the_skill():
    backend = IgnoresStopBackend(steps=2)
    controller = make_controller(backend, make_limits(skill_timeout_s=0.05, stop_timeout_s=0.05))
    with pytest.raises(StopError):
        await controller.run(req("open", hand="right"), "t1")
    # The timed-out run has ended, but its motion thread is still going.
    busy = await controller.run(req("close", hand="left"), "t2")
    assert busy.failure_code is FailureCode.BUSY
    assert busy.detail == "the last motion has not stopped"

    backend.release.set()
    await asyncio.sleep(0.1)  # the released motion finishes its steps
    assert (await controller.run(req("close", hand="left"), "t3")).success


async def test_a_backend_error_freezes_the_hands():
    backend = FailingMoveBackend()
    controller = make_controller(backend, make_limits())
    with pytest.raises(RuntimeError, match="motor fault"):
        await controller.run(req("open", hand="right"), "t1")
    assert backend.hold_calls == 1
    assert (await controller.run(req("close", hand="right"), "t2")).success


async def test_no_motion_starts_while_an_idle_stop_is_freezing():
    backend = BlockingHoldBackend()
    controller = make_controller(backend, make_limits())
    stop = asyncio.create_task(controller.run(req("stop"), "t1"))
    assert await asyncio.to_thread(backend.hold_started.wait, 1)
    before = right_position(backend)

    busy = await controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.13)), "t2")

    assert busy.failure_code is FailureCode.BUSY
    assert right_position(backend) == before
    backend.release_hold.set()
    assert (await stop).success
    assert (await controller.run(req("open", hand="right"), "t3")).success


async def test_no_motion_starts_after_a_preempted_motion_until_the_freeze_ends():
    backend = BlockingHoldBackend(steps=100)
    controller = make_controller(backend, make_limits())
    move = asyncio.create_task(
        controller.run(req("move_to", hand="right", pose=pose(0.3, 0.1, 0.14)), "t1")
    )
    await asyncio.sleep(0.05)
    stop = asyncio.create_task(controller.run(req("stop"), "t2"))
    assert await asyncio.to_thread(backend.hold_started.wait, 1)

    # The stopped motion has released its busy flag, but hold() is still running.
    assert (await move).failure_code is FailureCode.STOPPED
    busy = await controller.run(req("open", hand="right"), "t3")

    assert busy.failure_code is FailureCode.BUSY
    backend.release_hold.set()
    assert (await stop).success
    assert (await controller.run(req("open", hand="right"), "t4")).success


async def test_cancel_without_a_task_id_stops_a_motion_started_without_one():
    backend = FakeBackend(steps=100, step_time_s=0.01)
    controller = make_controller(backend, make_limits())
    move = asyncio.create_task(controller.run(req("open", hand="right"), None))
    await asyncio.sleep(0.05)
    await controller.cancel(None)
    with pytest.raises(SkillCancelled):
        await asyncio.wait_for(move, 0.5)


class SettlesShortBackend(FakeBackend):
    """Like a real controller, stops a little short of each target (0.6 mm in x)."""

    def move_to(self, hand, target, stop):
        outcome = super().move_to(hand, target, stop)
        if outcome.failure_code is None:
            with self._lock:
                p = self._state[hand].pose
                x, y, z = p.position
                self._state[hand].pose = Pose(p.frame, (x - 0.0006, y, z), p.orientation)
        return outcome


def step_x(dx: float, start: float = 0.3):
    return req("move_to", hand="right", pose=pose(start + dx, 0.1, 0.1))


async def test_full_step_after_a_successful_move_is_measured_from_its_target():
    backend = SettlesShortBackend()
    controller = make_controller(backend, make_limits())
    assert (await controller.run(step_x(0.04), "t1")).success

    # 0.0499 m from the last target, but 0.0505 m from where the hand stopped.
    result = await controller.run(step_x(0.0899), "t2")

    assert result.success
    assert right_position(backend)[0] == pytest.approx(0.3893)


async def test_steps_are_measured_from_the_observed_pose_after_a_stop():
    backend = SettlesShortBackend(steps=100, step_time_s=0.01)
    controller = make_controller(backend, make_limits())
    move = asyncio.create_task(controller.run(step_x(0.05), "t1"))
    await asyncio.sleep(0.1)
    await controller.run(req("stop"), "t2")
    assert (await move).failure_code is FailureCode.STOPPED

    # Within one step of the stopped move's target, but not of where the hand is.
    result = await controller.run(step_x(0.09), "t3")

    assert result.failure_code is FailureCode.STEP_TOO_LARGE


@pytest.mark.parametrize("skill", ["open", "close"])
async def test_steps_are_measured_from_the_observed_pose_after_the_fingers_move(skill):
    backend = SettlesShortBackend()
    controller = make_controller(backend, make_limits())
    assert (await controller.run(step_x(0.04), "t1")).success
    assert (await controller.run(req(skill, hand="right"), "t2")).success

    result = await controller.run(step_x(0.0899), "t3")

    assert result.failure_code is FailureCode.STEP_TOO_LARGE


async def test_a_refused_move_keeps_the_last_target():
    backend = SettlesShortBackend()
    controller = make_controller(backend, make_limits())
    assert (await controller.run(step_x(0.04), "t1")).success
    assert (await controller.run(step_x(0.2), "t2")).failure_code is FailureCode.STEP_TOO_LARGE
    assert (await controller.run(step_x(0.0899), "t3")).success


async def test_the_last_target_is_per_hand():
    backend = SettlesShortBackend()
    controller = make_controller(backend, make_limits())
    assert (await controller.run(step_x(0.04), "t1")).success
    left = backend.observe()["left"].pose.position
    far_left = req("move_to", hand="left", pose=pose(left[0] + 0.0506, left[1], left[2]))
    assert (await controller.run(far_left, "t2")).failure_code is FailureCode.STEP_TOO_LARGE


async def test_cancel_for_another_task_does_not_stop_the_motion():
    backend = FakeBackend(steps=20, step_time_s=0.01)
    controller = make_controller(backend, make_limits())
    move = asyncio.create_task(controller.run(req("open", hand="right"), "t1"))
    await asyncio.sleep(0.03)
    await controller.cancel("other")
    assert (await move).success


async def test_grasp_reports_held_and_contact(controller):
    result = await controller.run(req("close", hand="right"), "t1")
    assert result.success
    assert result.held["right"] is True
    assert result.contact["right"]
    released = await controller.run(req("open", hand="right"), "t2")
    assert released.held["right"] is False


async def test_slip_is_a_completed_result_with_success_false():
    controller = make_controller(
        FakeBackend(reachable_objects={"right"}, slipping={"right"}), make_limits()
    )
    result = await controller.run(req("close", hand="right"), "t1")
    assert result.skill is Skill.CLOSE
    assert not result.success
    assert result.failure_code is FailureCode.SLIPPED
    assert result.held["right"] is False


async def test_aclose_stops_and_shuts_down_the_backend(controller, backend):
    await controller.aclose()
    assert backend.shut_down
    assert backend.hold_calls == 1


async def test_aclose_shuts_down_even_when_the_stop_times_out():
    backend = IgnoresStopBackend()
    controller = make_controller(backend, make_limits(stop_timeout_s=0.05))
    move = asyncio.create_task(controller.run(req("open", hand="right"), "t1"))
    await asyncio.sleep(0.02)
    with pytest.raises(StopError):
        await controller.aclose()
    assert backend.shut_down
    backend.release.set()
    await move


class NotSettledBackend(FakeBackend):
    def move_to(self, hand, target, stop):
        super().move_to(hand, target, stop)
        return MotionOutcome(FailureCode.NOT_SETTLED, "the hand did not settle at the target")


async def test_not_settled_calls_hold_to_relieve_actuator_torque():
    backend = NotSettledBackend(steps=2, step_time_s=0.001)
    controller = make_controller(backend, make_limits())
    result = await controller.run(req("move_to", hand="right", pose=pose(0.31, 0.1, 0.1)), "t1")
    assert not result.success
    assert result.failure_code is FailureCode.NOT_SETTLED
    assert backend.hold_calls == 1


def test_path_check_is_required_by_default_and_gates_unbounded_steps_and_move_path():
    with pytest.raises(ValueError, match="does not satisfy require_path_check"):
        RobotController(FakeBackend(), make_limits())

    ee_backend = FakeBackend(path_check=PathCheck.EE_WORKSPACE, supports_move_path=False)
    with pytest.raises(ValueError, match="does not satisfy require_path_check"):
        RobotController(ee_backend, make_limits())
    # Explicitly opting into EE_WORKSPACE works for bounded move_to.
    RobotController(ee_backend, make_limits(), require_path_check=PathCheck.EE_WORKSPACE)

    # Lowering to EE_WORKSPACE still blocks unbounded steps and move_path.
    with pytest.raises(ValueError, match="unbounded max_step_m"):
        RobotController(
            ee_backend,
            make_limits(max_step_m=None),
            require_path_check=PathCheck.EE_WORKSPACE,
        )
    ee_with_path = FakeBackend(path_check=PathCheck.EE_WORKSPACE, supports_move_path=True)
    with pytest.raises(ValueError, match="move_path requires PathCheck.COLLISION"):
        RobotController(ee_with_path, make_limits(), require_path_check=PathCheck.EE_WORKSPACE)

    # COLLISION passes default policy including unbounded steps and move_path.
    col_backend = FakeBackend(path_check=PathCheck.COLLISION, supports_move_path=True)
    ctrl = RobotController(col_backend, make_limits(max_step_m=None, max_step_rad=None))
    assert ctrl.limits.max_step_m is None


async def test_move_path_runs_and_enforces_path_limits_and_zones():
    limits = make_limits(
        max_waypoints=2,
        max_path_length_m=0.3,
        keep_out_zones=(BoxZone("pillar", (0.44, 0.05, 0.05), (0.46, 0.15, 0.15)),),
        safety_planes=(SafetyPlane("wall", (1.0, 0.0, 0.0), 0.55),),
    )
    backend = FakeBackend(steps=5, step_time_s=0.001, path_check=PathCheck.COLLISION)
    controller = RobotController(backend, limits)

    # Valid path (exceeds single-step max_step_m=0.05, allowed by move_path)
    ok = await controller.run(
        req("move_path", hand="right", waypoints=[pose(0.4, 0.1, 0.1), pose(0.4, 0.1, 0.2)]),
        "t1",
    )
    assert ok.success is True
    assert right_position(backend) == pytest.approx((0.4, 0.1, 0.2))

    # Too many waypoints -> path_too_long with path limits
    too_many = await controller.run(
        req(
            "move_path",
            hand="right",
            waypoints=[pose(0.4, 0.1, 0.2), pose(0.41, 0.1, 0.2), pose(0.42, 0.1, 0.2)],
        ),
        "t2",
    )
    assert too_many.failure_code is FailureCode.PATH_TOO_LONG
    assert too_many.limits == {"max_waypoints": 2, "max_path_length_m": 0.3}

    # Path length > 0.3 m -> path_too_long
    too_long = await controller.run(
        req("move_path", hand="right", waypoints=[pose(0.2, 0.1, 0.2), pose(0.4, 0.1, 0.2)]),
        "t3",
    )
    assert too_long.failure_code is FailureCode.PATH_TOO_LONG

    # Waypoint inside keep-out zone -> out_of_workspace naming waypoint index
    in_zone = await controller.run(
        req("move_path", hand="right", waypoints=[pose(0.4, 0.1, 0.2), pose(0.45, 0.1, 0.1)]),
        "t4",
    )
    assert in_zone.failure_code is FailureCode.OUT_OF_WORKSPACE
    assert "waypoint 1" in (in_zone.detail or "") and "pillar" in (in_zone.detail or "")

    # Waypoint violates safety plane -> out_of_workspace
    past_wall = await controller.run(
        req("move_path", hand="right", waypoints=[pose(0.58, 0.1, 0.2)]),
        "t5",
    )
    assert past_wall.failure_code is FailureCode.OUT_OF_WORKSPACE
    assert "wall" in (past_wall.detail or "")

    # Wrong frame in waypoint -> RequestError
    with pytest.raises(RequestError, match="waypoints\\[0\\]\\.frame"):
        await controller.run(
            req("move_path", hand="right", waypoints=[pose(0.4, 0.1, 0.2, frame="tool")]),
            "t6",
        )


async def test_safety_state_blocks_motion_on_estop_and_revision_drift():
    ctrl_limits = ControllerLimits(
        workspace=Workspace("world", (0.0, -0.5, 0.0), (0.6, 0.5, 0.5)),
        revision="rev-1",
    )
    backend = FakeBackend(
        steps=5,
        step_time_s=0.001,
        path_check=PathCheck.COLLISION,
        controller_limits=ctrl_limits,
        safety_state=SafetyState(
            mode=SafetyMode.ESTOP, speed_scale=0.0, detail="door open", limits_revision="rev-1"
        ),
    )
    controller = RobotController(backend)

    before = right_position(backend)
    estopped = await controller.run(req("move_to", hand="right", pose=pose(0.32, 0.1, 0.1)), "t1")
    assert estopped.failure_code is FailureCode.SAFETY_STOPPED
    assert estopped.detail == "door open"
    assert estopped.safety is not None and estopped.safety["mode"] == "estop"
    assert right_position(backend) == before

    # Recover to NORMAL with matching revision -> succeeds
    backend.current_safety_state = SafetyState(mode=SafetyMode.NORMAL, limits_revision="rev-1")
    ok = await controller.run(req("move_to", hand="right", pose=pose(0.32, 0.1, 0.1)), "t2")
    assert ok.success is True

    # Live state without limits_revision is not treated as drift
    backend.current_safety_state = SafetyState(mode=SafetyMode.NORMAL)
    no_rev = await controller.run(req("move_to", hand="right", pose=pose(0.34, 0.1, 0.1)), "t3")
    assert no_rev.success is True

    # Controller safety revision drifts -> blocked before moving
    backend.current_safety_state = SafetyState(mode=SafetyMode.NORMAL, limits_revision="rev-2")
    drifted = await controller.run(req("move_to", hand="right", pose=pose(0.36, 0.1, 0.1)), "t4")
    assert drifted.failure_code is FailureCode.SAFETY_STOPPED
    assert "changed since startup" in (drifted.detail or "")
    assert right_position(backend) == pytest.approx((0.34, 0.1, 0.1))


async def test_move_path_updates_commanded_pose_and_is_preemptible_by_stop():
    class SettlesShortPathBackend(FakeBackend):
        def move_path(self, hand, waypoints, stop, *, blend_radius_m=0.0, speed_scale=1.0):
            outcome = super().move_path(
                hand, waypoints, stop, blend_radius_m=blend_radius_m, speed_scale=speed_scale
            )
            if outcome.failure_code is None:
                with self._lock:
                    p = self._state[hand].pose
                    x, y, z = p.position
                    self._state[hand].pose = Pose(p.frame, (x - 0.0006, y, z), p.orientation)
            return outcome

    backend = SettlesShortPathBackend(steps=5, step_time_s=0.001, path_check=PathCheck.COLLISION)
    controller = RobotController(backend, make_limits(max_step_m=0.05))
    assert (
        await controller.run(
            req("move_path", hand="right", waypoints=[pose(0.34, 0.1, 0.1), pose(0.4, 0.1, 0.1)]),
            "t1",
        )
    ).success
    # Follow-up move_to is 0.0499 m from waypoints[-1] (0.4), but 0.0505 m from settled x (0.3994).
    assert (
        await controller.run(req("move_to", hand="right", pose=pose(0.4499, 0.1, 0.1)), "t2")
    ).success

    slow_backend = FakeBackend(steps=100, step_time_s=0.01, path_check=PathCheck.COLLISION)
    slow_ctrl = RobotController(slow_backend, make_limits())
    path_task = asyncio.create_task(
        slow_ctrl.run(
            req("move_path", hand="right", waypoints=[pose(0.35, 0.1, 0.1), pose(0.4, 0.1, 0.1)]),
            "t3",
        )
    )
    await asyncio.sleep(0.05)
    stopped = await asyncio.wait_for(slow_ctrl.run(req("stop"), "t4"), 0.5)
    path_res = await path_task
    assert stopped.success is True
    assert path_res.failure_code is FailureCode.STOPPED
    assert slow_backend.hold_calls == 1


async def test_configuration_is_reported_when_backend_sets_it_and_omitted_otherwise():
    plain = make_controller()
    obs_plain = (await plain.run(req("observe"), "t1")).to_dict()
    assert "configuration" not in obs_plain

    configured_backend = FakeBackend(
        configuration={"right": "shoulder_right,elbow_up,wrist_noflip"}
    )
    configured = make_controller(configured_backend)
    obs = (await configured.run(req("observe"), "t2")).to_dict()
    assert obs["configuration"] == {"right": "shoulder_right,elbow_up,wrist_noflip"}


@pytest.mark.parametrize("code", [FailureCode.SINGULARITY, FailureCode.CONFIGURATION_CHANGE])
async def test_singularity_and_configuration_change_outcomes_are_reported(code):
    class KinematicRefusalBackend(FakeBackend):
        def move_to(self, hand, target, stop):
            del hand, target, stop
            return MotionOutcome(code, f"rejected due to {code.value}")

    backend = KinematicRefusalBackend()
    controller = make_controller(backend)
    before = right_position(backend)
    result = await controller.run(req("move_to", hand="right", pose=pose(0.31, 0.1, 0.1)), "t1")
    assert result.success is False
    assert result.failure_code is code
    assert right_position(backend) == before


async def test_work_frames_transform_moves_paths_safety_checks_and_observe():
    # fixture_a is translated to (0.3, 0.1, 0.1) and rotated +90 deg around Z.
    rot_z_90 = (0.7071067811865476, 0.0, 0.0, 0.7071067811865476)
    frames = FrameCatalog(
        work_frames=(WorkFrame("fixture_a", "world", (0.3, 0.1, 0.1), rot_z_90),),
    )
    limits = make_limits(
        max_step_m=0.05,
        max_step_rad=2.0,
        keep_out_zones=(BoxZone("pillar", (0.29, 0.135, 0.08), (0.31, 0.145, 0.12)),),
    )
    backend = FakeBackend(steps=5, step_time_s=0.001, path_check=PathCheck.COLLISION)
    controller = RobotController(backend, limits, frames=frames)

    # In fixture_a, position (0.02, 0.0, 0.0) transforms to world (0.3, 0.12, 0.1).
    target_in_fixture = pose(0.02, 0.0, 0.0, frame="fixture_a")
    res = await controller.run(req("move_to", hand="right", pose=target_in_fixture), "t1")
    assert res.success is True
    assert right_position(backend) == pytest.approx((0.3, 0.12, 0.1), abs=1e-6)
    assert res.final_pose["right"]["frame"] == "world"

    # observe(frame="fixture_a") transforms world pose back into fixture_a.
    obs_fixture = await controller.run(req("observe", frame="fixture_a"), "t2")
    assert obs_fixture.success is True
    assert obs_fixture.final_pose["right"]["frame"] == "fixture_a"
    assert obs_fixture.final_pose["right"]["position"] == pytest.approx([0.02, 0.0, 0.0], abs=1e-6)

    # In fixture_a, (0.04, 0, 0) maps to world (0.3, 0.14, 0.1) which enters keep-out zone "pillar".
    blocked = await controller.run(
        req("move_to", hand="right", pose=pose(0.04, 0.0, 0.0, frame="fixture_a")), "t3"
    )
    assert blocked.failure_code is FailureCode.OUT_OF_WORKSPACE
    assert "pillar" in (blocked.detail or "")

    # move_path with mixed frames (fixture_a -> world) works seamlessly.
    mixed = await controller.run(
        req(
            "move_path",
            hand="right",
            waypoints=[pose(0.01, 0.0, 0.02, frame="fixture_a"), pose(0.32, 0.12, 0.12)],
        ),
        "t4",
    )
    assert mixed.success is True
    assert right_position(backend) == pytest.approx((0.32, 0.12, 0.12), abs=1e-6)

    # Unknown frame lists known frames on observe / move_to.
    with pytest.raises(RequestError, match="fixture_a"):
        await controller.run(req("observe", frame="unknown"), "t5")


async def test_multi_tool_selection_tracks_tcp_steps_and_reports_active_tool():
    tool_a = ToolFrame("cup_a", "tool0", (0.0, 0.0, 0.10))
    tool_b = ToolFrame("cup_b", "tool0", (0.10, 0.0, 0.10))
    ctrl_frames = FrameCatalog(
        base_frame="world",
        tools={"right": (tool_a, tool_b)},
        active_tools={"right": "cup_a"},
        revision="frames-1",
    )
    backend = FakeBackend(
        steps=5,
        step_time_s=0.001,
        path_check=PathCheck.COLLISION,
        controller_frames=ctrl_frames,
        supports_tool_selection=True,
        safety_state=SafetyState(mode=SafetyMode.NORMAL, frames_revision="frames-1"),
    )
    controller = RobotController(backend, make_limits(max_step_m=0.05))

    # Right hand starts with cup_a at (0.3, 0.1, 0.1), so cup_b is at (0.4, 0.1, 0.1).
    # Moving cup_b by +0.02 m in x -> target (0.42, 0.1, 0.1) is within max_step_m=0.05!
    res = await controller.run(
        req("move_to", hand="right", pose=pose(0.42, 0.1, 0.1), tool="cup_b"), "t1"
    )
    assert res.success is True
    assert backend.last_tool == "cup_b"
    assert res.tool == {"right": "cup_b"}
    assert res.final_pose["right"]["position"] == pytest.approx([0.42, 0.1, 0.1], abs=1e-6)
    # Subsequent observe stays consistent with the switched active tool (no flip/jump).
    obs = await controller.run(req("observe"), "t1b")
    assert obs.tool == {"right": "cup_b"}
    assert obs.final_pose["right"]["position"] == pytest.approx([0.42, 0.1, 0.1], abs=1e-6)
    assert right_position(backend) == pytest.approx((0.42, 0.1, 0.1), abs=1e-6)

    # A follow-up move_to omitting tool continues using the live active tool (cup_b).
    follow = await controller.run(req("move_to", hand="right", pose=pose(0.43, 0.1, 0.1)), "t1c")
    assert follow.success is True
    assert backend.last_tool == "cup_b"
    assert follow.tool == {"right": "cup_b"}
    assert follow.final_pose["right"]["position"] == pytest.approx([0.43, 0.1, 0.1], abs=1e-6)

    # Unknown tool fails with RequestError before moving.
    with pytest.raises(RequestError, match="unknown tool"):
        await controller.run(
            req("move_to", hand="right", pose=pose(0.42, 0.1, 0.1), tool="weld_torch"), "t2"
        )

    # Missing frames_revision on live SafetyState is not treated as drift; switching back
    # to cup_a converts (0.43, 0.1, 0.1) -> (0.33, 0.1, 0.1), so (0.34, 0.1, 0.1) is +0.01 m.
    backend.current_safety_state = SafetyState(mode=SafetyMode.NORMAL)
    back = await controller.run(
        req("move_to", hand="right", pose=pose(0.34, 0.1, 0.1), tool="cup_a"), "t3"
    )
    assert back.success is True
    assert back.tool == {"right": "cup_a"}
    assert (await controller.run(req("observe"), "t3b")).tool == {"right": "cup_a"}

    # Changed frames_revision triggers SAFETY_STOPPED before motion; observe stays allowed.
    backend.current_safety_state = SafetyState(mode=SafetyMode.NORMAL, frames_revision="frames-2")
    drifted = await controller.run(
        req("move_to", hand="right", pose=pose(0.35, 0.1, 0.1), tool="cup_a"), "t4"
    )
    assert drifted.failure_code is FailureCode.SAFETY_STOPPED
    assert "frame configuration changed" in (drifted.detail or "")
    assert (await controller.run(req("observe"), "t5")).success is True


async def test_adapter_frames_revision_does_not_trigger_controller_drift():
    """Adapter-only frames revision is displayed on the card but does not drive controller drift."""
    ctrl_frames = FrameCatalog(
        base_frame="world",
        tools={"right": (ToolFrame("palm", "tool0"),)},
        revision=None,
    )
    adapter_frames = FrameCatalog(
        work_frames=(WorkFrame("tray", "world", (0.1, 0.0, 0.0)),),
        revision="adapter-cell-v1",
    )
    backend = FakeBackend(
        steps=5,
        step_time_s=0.001,
        path_check=PathCheck.COLLISION,
        controller_frames=ctrl_frames,
        safety_state=SafetyState(mode=SafetyMode.NORMAL, frames_revision="hw-rev-99"),
    )
    controller = RobotController(backend, make_limits(max_step_m=0.05), frames=adapter_frames)
    assert controller.frames.revision == "adapter-cell-v1"

    # Controller had no startup frames revision, so live hw-rev-99 must not falsely block motion.
    res = await controller.run(req("move_to", hand="right", pose=pose(0.32, 0.1, 0.1)), "t1")
    assert res.success is True


def test_supports_tool_selection_requires_tool_kwarg_at_startup():
    class BadMultiToolBackend(FakeBackend):
        @property
        def supports_tool_selection(self) -> bool:
            return True

        def move_to(self, hand, target, stop):  # missing 'tool' kwarg
            return super().move_to(hand, target, stop)

    class BareKwargsBackend(FakeBackend):
        @property
        def supports_tool_selection(self) -> bool:
            return True

        def move_to(self, hand, target, stop, **kwargs):  # bare **kwargs without explicit 'tool'
            return super().move_to(hand, target, stop)

    with pytest.raises(ValueError, match="must accept explicit keyword argument 'tool'"):
        RobotController(BadMultiToolBackend(), make_limits(), require_path_check=PathCheck.NONE)
    with pytest.raises(ValueError, match="must accept explicit keyword argument 'tool'"):
        RobotController(BareKwargsBackend(), make_limits(), require_path_check=PathCheck.NONE)


async def test_refused_multi_tool_move_reports_live_active_tool_and_pose():
    """Pre-motion refusal must report the live active tool/pose, never the unswitched request."""
    tool_a = ToolFrame("cup_a", "tool0", (0.0, 0.0, 0.10))
    tool_b = ToolFrame("cup_b", "tool0", (0.10, 0.0, 0.10))
    ctrl_frames = FrameCatalog(
        base_frame="world",
        tools={"right": (tool_a, tool_b)},
        active_tools={"right": "cup_a"},
    )
    backend = FakeBackend(
        steps=5,
        step_time_s=0.001,
        path_check=PathCheck.COLLISION,
        controller_frames=ctrl_frames,
        supports_tool_selection=True,
    )
    controller = RobotController(backend, make_limits(max_step_m=0.05))

    # cup_a starts at (0.30, 0.1, 0.1) so cup_b is at (0.40, 0.1, 0.1).
    # Target (0.50, 0.1, 0.1) for cup_b is +0.10 m (> max_step_m=0.05) -> refused before moving.
    refused = await controller.run(
        req("move_to", hand="right", pose=pose(0.50, 0.1, 0.1), tool="cup_b"), "t1"
    )
    assert refused.failure_code is FailureCode.STEP_TOO_LARGE
    assert backend.last_tool is None
    assert refused.tool == {"right": "cup_a"}
    assert refused.final_pose["right"]["position"] == pytest.approx([0.30, 0.1, 0.1], abs=1e-6)

    # A subsequent move omitting tool still targets live cup_a safely from (0.30, 0.1, 0.1).
    ok = await controller.run(req("move_to", hand="right", pose=pose(0.32, 0.1, 0.1)), "t2")
    assert ok.success is True
    assert ok.tool == {"right": "cup_a"}
    assert ok.final_pose["right"]["position"] == pytest.approx([0.32, 0.1, 0.1], abs=1e-6)
