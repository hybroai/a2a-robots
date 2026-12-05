import math
import threading
import time

import numpy as np
import pytest

from a2a_robots import BoxZone, FailureCode, PathCheck, Pose, SafetyLimits, ToolFrame, Workspace
from a2a_robots.planning import JointTrajectory, PlanError, Planner
from a2a_robots_pollen import (
    FakeReachySDK,
    Reachy2Backend,
    Reachy2Planner,
    hand_joints,
    matrix_to_pose,
    pose_error,
    pose_to_matrix,
)


def _offset_pose(pose: Pose, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Pose:
    x, y, z = pose.position
    return Pose(pose.frame, (x + dx, y + dy, z + dz), pose.orientation)


def test_pose_matrix_round_trip():
    original = Pose("world", (0.25, -0.18, 0.14), (0.92388, 0.0, 0.382683, 0.0))
    mat = pose_to_matrix(original)
    restored = matrix_to_pose(mat, "world")
    pos_err, ori_err = pose_error(original, restored)
    assert pos_err < 1e-6
    assert ori_err < 1e-5


def test_pose_to_matrix_rejects_zero_quaternion():
    with pytest.raises(ValueError, match="zero"):
        pose_to_matrix(Pose("world", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)))


def test_plan_is_speed_limited_and_reaches_target():
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    q0 = reachy.r_arm.get_current_positions(degrees=False)
    start = dict(zip(joints, q0, strict=True))
    start_pose = matrix_to_pose(reachy.r_arm.forward_kinematics(q0, degrees=False), "world")
    target = _offset_pose(start_pose, dx=0.02, dz=0.01)

    max_speed = 0.25
    dt = 0.02
    planner = Reachy2Planner({"right": reachy.r_arm}, max_speed_rad_s=max_speed)
    trajectory = planner.plan("right", start, target, dt)

    assert trajectory.joints == joints
    assert trajectory.dt == dt
    assert len(trajectory.points) >= 5

    points = [tuple(q0)] + list(trajectory.points)
    for a, b in zip(points, points[1:], strict=False):
        max_step = max(abs(vb - va) for va, vb in zip(a, b, strict=True))
        assert max_step / dt <= max_speed * 1.01

    final_fk = reachy.r_arm.forward_kinematics(trajectory.points[-1], degrees=False)
    pos_err, ori_err = pose_error(matrix_to_pose(final_fk, "world"), target)
    assert pos_err <= 0.005
    assert ori_err <= 0.05


def test_unreachable_target_raises_plan_error():
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    start = dict(zip(joints, reachy.r_arm.get_current_positions(degrees=False), strict=True))
    planner = Reachy2Planner({"right": reachy.r_arm})

    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, Pose("world", (5.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), 0.02)

    assert exc_info.value.failure_code is FailureCode.UNREACHABLE


def test_realtime_move_paces_control_steps():
    reachy = FakeReachySDK()
    backend = Reachy2Backend(reachy, realtime=True, max_speed_rad_s=0.25)
    start_pose = backend.observe()["right"].pose
    target = _offset_pose(start_pose, dz=0.01)

    t0 = time.monotonic()
    outcome = backend.move_to("right", target, threading.Event())
    elapsed = time.monotonic() - t0

    assert outcome.failure_code is None
    # Minimum-jerk 7-DoF trajectory for 1 cm takes > 4 steps (>= 0.08 s at 20 ms).
    assert elapsed >= 0.08


class ScriptedPlanner(Planner):
    def __init__(self, trajectory: JointTrajectory) -> None:
        self.trajectory = trajectory
        self.calls = 0

    def plan(self, hand, start, target, dt):
        del hand, start, target, dt
        self.calls += 1
        return self.trajectory


def test_backend_uses_custom_planner_and_validates_joint_names():
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    bad_planner = ScriptedPlanner(
        JointTrajectory(("wrong_joint",), ((0.0,),), 0.02),
    )
    backend = Reachy2Backend(reachy, realtime=False, planner=bad_planner)
    target = backend.observe()["right"].pose

    with pytest.raises(ValueError, match="expected"):
        backend.move_to("right", target, threading.Event())
    assert bad_planner.calls == 1


def test_backend_executes_valid_custom_planner_trajectory():
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    q0 = np.array(reachy.r_arm.get_current_positions(degrees=False))
    q_goal = q0.copy()
    q_goal[0] += 0.05
    target = matrix_to_pose(reachy.r_arm.forward_kinematics(q_goal, degrees=False), "world")

    custom = ScriptedPlanner(
        JointTrajectory(
            joints,
            (
                tuple((q0 + 0.5 * (q_goal - q0)).tolist()),
                tuple(q_goal.tolist()),
            ),
            0.02,
        )
    )
    backend = Reachy2Backend(reachy, realtime=False, planner=custom)
    outcome = backend.move_to("right", target, threading.Event())

    assert outcome.failure_code is None
    assert custom.calls == 1
    assert reachy.r_arm.get_current_positions(degrees=False)[0] == pytest.approx(
        float(q_goal[0]), abs=1e-6
    )


def test_fk_failure_during_plan_converts_to_unreachable():
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    q0 = reachy.r_arm.get_current_positions(degrees=False)
    start = dict(zip(joints, q0, strict=True))
    start_pose = matrix_to_pose(reachy.r_arm.forward_kinematics(q0, degrees=False), "world")

    def broken_fk(*args, **kwargs):
        raise ValueError("No solution found for the given joints")

    reachy.r_arm.forward_kinematics = broken_fk  # type: ignore[method-assign]
    planner = Reachy2Planner({"right": reachy.r_arm})

    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, start_pose, 0.02)

    assert exc_info.value.failure_code is FailureCode.UNREACHABLE


def test_far_ik_configuration_is_rejected():
    """An elbow-flip-sized joint jump for a small pose step must not be streamed."""
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    q0 = reachy.r_arm.get_current_positions(degrees=False)
    start = dict(zip(joints, q0, strict=True))
    start_pose = matrix_to_pose(reachy.r_arm.forward_kinematics(q0, degrees=False), "world")
    target = _offset_pose(start_pose, dz=0.01)

    far = list(q0)
    far[0] = q0[0] + math.pi

    def flipped_ik(target_matrix, q0=None, degrees=True):
        del target_matrix, q0, degrees
        return far

    reachy.r_arm.inverse_kinematics = flipped_ik  # type: ignore[method-assign]
    # FK of the far config will not match the nearby target, so stub FK to the target
    # pose so only the joint-delta gate rejects the plan.
    target_mat = pose_to_matrix(target)

    def matching_fk(joints_positions=None, degrees=True):
        del joints_positions, degrees
        return target_mat

    reachy.r_arm.forward_kinematics = matching_fk  # type: ignore[method-assign]
    planner = Reachy2Planner({"right": reachy.r_arm}, max_joint_delta_rad=1.0)

    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, target, 0.02)

    assert exc_info.value.failure_code is FailureCode.CONFIGURATION_CHANGE
    assert "configuration change" in exc_info.value.detail


def test_planner_checks_intermediate_ee_poses_against_configured_limits():
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    q0 = reachy.r_arm.get_current_positions(degrees=False)
    start = dict(zip(joints, q0, strict=True))
    start_pose = matrix_to_pose(reachy.r_arm.forward_kinematics(q0, degrees=False), "world")
    target = _offset_pose(start_pose, dx=0.04)

    planner = Reachy2Planner({"right": reachy.r_arm})
    assert planner.path_check is PathCheck.EE_WORKSPACE
    mid_x = start_pose.position[0] + 0.02
    mid_y = start_pose.position[1]
    mid_z = start_pose.position[2]
    planner.set_limits(
        SafetyLimits(
            workspace=Workspace("world", (-0.5, -0.8, -0.5), (0.8, 0.8, 0.8)),
            keep_out_zones=(
                BoxZone(
                    "mid_barrier",
                    (mid_x - 0.005, mid_y - 0.1, mid_z - 0.1),
                    (mid_x + 0.005, mid_y + 0.1, mid_z + 0.1),
                ),
            ),
        )
    )
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, target, 0.02)
    assert exc_info.value.failure_code is FailureCode.OUT_OF_WORKSPACE
    assert "mid_barrier" in exc_info.value.detail


def test_planner_rejects_singularity_allows_escape_and_bounds_fk_calls():
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    bent_q = list(reachy.r_arm.get_current_positions(degrees=False))
    # Fully straight elbow + aligned wrist -> singular configuration.
    singular_q = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Measure extra FK calls on a long trajectory (>150 points) so gRPC overhead stays bounded.
    fk_calls = 0
    orig_fk = reachy.r_arm.forward_kinematics

    def counting_fk(joints_positions=None, degrees=True):
        nonlocal fk_calls
        fk_calls += 1
        return orig_fk(joints_positions, degrees=degrees)

    long_goal_q = list(bent_q)
    long_goal_q[0] += 0.8
    start_pose = matrix_to_pose(orig_fk(bent_q, degrees=False), "world")
    long_target = matrix_to_pose(orig_fk(long_goal_q, degrees=False), "world")
    orig_ik = reachy.r_arm.inverse_kinematics
    reachy.r_arm.inverse_kinematics = (  # type: ignore[method-assign]
        lambda target_matrix, q0=None, degrees=True: list(long_goal_q)
    )
    reachy.r_arm.forward_kinematics = counting_fk  # type: ignore[method-assign]

    planner_no_sing = Reachy2Planner({"right": reachy.r_arm}, min_singular_value=None)
    fk_calls = 0
    dry_traj = planner_no_sing.plan(
        "right", dict(zip(joints, bent_q, strict=True)), long_target, 0.02
    )
    baseline_fk_calls = fk_calls
    assert len(dry_traj.points) > 150

    planner = Reachy2Planner({"right": reachy.r_arm}, min_singular_value=0.05)
    fk_calls = 0
    traj = planner.plan("right", dict(zip(joints, bent_q, strict=True)), long_target, 0.02)
    assert traj.points
    # Bounded to at most 5 samples * (1 + 7) = 40 extra FK calls even on >150-point paths.
    assert fk_calls - baseline_fk_calls <= 40

    reachy.r_arm.forward_kinematics = orig_fk  # type: ignore[method-assign]
    singular_pose = matrix_to_pose(orig_fk(singular_q, degrees=False), "world")
    reachy.r_arm.inverse_kinematics = (  # type: ignore[method-assign]
        lambda target_matrix, q0=None, degrees=True: list(singular_q)
    )
    planner_wide = Reachy2Planner(
        {"right": reachy.r_arm}, max_joint_delta_rad=2.0, min_singular_value=0.05
    )
    with pytest.raises(PlanError) as exc_info:
        planner_wide.plan(
            "right",
            dict(zip(joints, bent_q, strict=True)),
            singular_pose,
            0.02,
        )
    assert exc_info.value.failure_code is FailureCode.SINGULARITY

    # Escaping from the singular posture back to the bent posture succeeds.
    reachy.r_arm.inverse_kinematics = (  # type: ignore[method-assign]
        lambda target_matrix, q0=None, degrees=True: list(bent_q)
    )
    escape = planner_wide.plan(
        "right",
        dict(zip(joints, singular_q, strict=True)),
        start_pose,
        0.02,
    )
    assert escape.points

    # Re-commanding the current singular pose (zero motion) is allowed.
    reachy.r_arm.inverse_kinematics = (  # type: ignore[method-assign]
        lambda target_matrix, q0=None, degrees=True: list(singular_q)
    )
    noop = planner_wide.plan(
        "right",
        dict(zip(joints, singular_q, strict=True)),
        singular_pose,
        0.02,
    )
    assert noop.points
    reachy.r_arm.inverse_kinematics = orig_ik  # type: ignore[method-assign]


def test_singularity_check_inspects_bounded_interior_checkpoints():
    from a2a_robots.planning import sample_joint_progress_indices

    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    q0 = list(reachy.r_arm.get_current_positions(degrees=False))
    goal_q = list(q0)
    goal_q[0] += 0.8
    start = dict(zip(joints, q0, strict=True))
    target = matrix_to_pose(reachy.r_arm.forward_kinematics(goal_q, degrees=False), "world")
    orig_ik = reachy.r_arm.inverse_kinematics
    reachy.r_arm.inverse_kinematics = (  # type: ignore[method-assign]
        lambda target_matrix, q0=None, degrees=True: list(goal_q)
    )
    planner_no_sing = Reachy2Planner({"right": reachy.r_arm}, min_singular_value=None)
    dry_run = planner_no_sing.plan("right", start, target, 0.02)
    sample_indices = sample_joint_progress_indices(q0, dry_run.points, max_samples=5, step_rad=0.2)
    assert 3 <= len(sample_indices) <= 5
    # Pick an off-midpoint interior checkpoint (first quarter/fifth of joint travel).
    interior = dry_run.points[sample_indices[0]]
    assert sample_indices[0] != len(dry_run.points) // 2

    planner = Reachy2Planner({"right": reachy.r_arm}, min_singular_value=0.05)
    orig_sigma_min = planner._sigma_min

    def sigma_with_interior_dip(arm, q_rad, tool_tf, *, eps=1e-4):
        if np.allclose(np.asarray(q_rad), np.asarray(interior), atol=1e-9):
            return 0.01
        return orig_sigma_min(arm, q_rad, tool_tf, eps=eps)

    planner._sigma_min = sigma_with_interior_dip  # type: ignore[method-assign]
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, target, 0.02)
    assert exc_info.value.failure_code is FailureCode.SINGULARITY
    reachy.r_arm.inverse_kinematics = orig_ik  # type: ignore[method-assign]


def test_singularity_jacobian_falls_back_to_backward_difference_at_upper_joint_limit():
    reachy = FakeReachySDK()
    assert reachy.r_arm is not None
    joints = hand_joints("right")
    q0 = list(reachy.r_arm.get_current_positions(degrees=False))
    orig_fk = reachy.r_arm.forward_kinematics
    upper_limit = q0[0] + 0.02

    def limited_fk(joints_positions=None, degrees=True):
        if joints_positions is not None and not degrees and joints_positions[0] > upper_limit:
            raise ValueError("joint 0 exceeds upper limit")
        return orig_fk(joints_positions, degrees=degrees)

    goal_q = list(q0)
    goal_q[0] = upper_limit  # sits right on the upper limit so +eps raises ValueError
    target = matrix_to_pose(orig_fk(goal_q, degrees=False), "world")

    reachy.r_arm.forward_kinematics = limited_fk  # type: ignore[method-assign]
    reachy.r_arm.inverse_kinematics = (  # type: ignore[method-assign]
        lambda target_matrix, q0=None, degrees=True: list(goal_q)
    )
    planner = Reachy2Planner({"right": reachy.r_arm}, min_singular_value=0.05)
    traj = planner.plan("right", dict(zip(joints, q0, strict=True)), target, 0.02)
    assert traj.points


def test_custom_tool_frame_offsets_observe_and_move_in_pollen():
    plain_backend = Reachy2Backend(FakeReachySDK(), realtime=False)
    plain_pose = plain_backend.observe()["right"].pose

    suction = ToolFrame("suction_cup", "right_end_effector", (0.0, 0.0, 0.05))
    backend = Reachy2Backend(FakeReachySDK(), realtime=False, tools={"right": suction})
    frames = backend.controller_frames()
    assert frames.active_tools["right"] == "suction_cup"
    assert frames.active_tools["left"] == "end_effector"

    state = backend.observe()["right"]
    assert state.tool == "suction_cup"
    assert math.dist(state.pose.position, plain_pose.position) == pytest.approx(0.05, abs=1e-4)

    target = _offset_pose(state.pose, dz=0.01)
    assert backend.move_to("right", target, threading.Event()).failure_code is None
    assert pose_error(backend.observe()["right"].pose, target)[0] <= 0.005
