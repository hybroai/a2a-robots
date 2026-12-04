import math
import threading
import time

import numpy as np
import pytest

from a2a_robots import BoxZone, FailureCode, PathCheck, Pose, SafetyLimits, ToolFrame, Workspace
from a2a_robots.planning import JointTrajectory, PlanError, Planner
from a2a_robots_lerobot import (
    SO_ARM_JOINTS,
    AnalyticArmKinematics,
    ArmSpec,
    FakeLeRobot,
    LeRobotArmBackend,
    LeRobotKinematicsPlanner,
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


def test_plan_is_speed_limited_and_reaches_target_5dof():
    robot = FakeLeRobot(bimanual=False, dof=5)
    spec = robot.arms["right"]
    obs = robot.get_observation()
    q0 = [math.radians(obs[k]) for k in spec.resolved_observation_keys()]
    start = dict(zip(spec.arm_joints, q0, strict=True))

    max_speed = 0.25
    dt = 0.02
    planner = LeRobotKinematicsPlanner(
        robot.arms, solvers=robot.kinematics, max_speed_rad_s=max_speed
    )
    start_pose = planner.forward_pose("right", q0)
    target = _offset_pose(start_pose, dx=0.02, dz=0.01)

    trajectory = planner.plan("right", start, target, dt)

    assert trajectory.joints == SO_ARM_JOINTS
    assert trajectory.dt == dt
    assert len(trajectory.points) >= 5

    points = [tuple(q0)] + list(trajectory.points)
    for a, b in zip(points, points[1:], strict=False):
        max_step = max(abs(vb - va) for va, vb in zip(a, b, strict=True))
        assert max_step / dt <= max_speed * 1.01

    reached = planner.forward_pose("right", trajectory.points[-1])
    pos_err, _ = pose_error(reached, target)
    assert pos_err <= 0.005


def test_plan_checks_orientation_when_enabled():
    robot = FakeLeRobot(bimanual=False, dof=6)
    spec = robot.arms["right"]
    obs = robot.get_observation()
    q0 = [math.radians(obs[k]) for k in spec.resolved_observation_keys()]
    start = dict(zip(spec.arm_joints, q0, strict=True))

    planner = LeRobotKinematicsPlanner(robot.arms, solvers=robot.kinematics)
    start_pose = planner.forward_pose("right", q0)
    target = _offset_pose(start_pose, dx=0.015, dz=0.01)

    trajectory = planner.plan("right", start, target, 0.02)
    reached = planner.forward_pose("right", trajectory.points[-1])
    pos_err, ori_err = pose_error(reached, target)
    assert pos_err <= 0.005
    assert ori_err <= 0.05


def test_plan_rejects_large_joint_step():
    robot = FakeLeRobot(bimanual=False, dof=5)
    spec = robot.arms["right"]
    obs = robot.get_observation()
    q0 = [math.radians(obs[k]) for k in spec.resolved_observation_keys()]
    start = dict(zip(spec.arm_joints, q0, strict=True))

    planner = LeRobotKinematicsPlanner(
        robot.arms, solvers=robot.kinematics, max_joint_delta_rad=0.005
    )
    start_pose = planner.forward_pose("right", q0)
    target = _offset_pose(start_pose, dx=-0.02, dz=0.02)

    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, target, 0.02)
    assert exc_info.value.failure_code is FailureCode.CONFIGURATION_CHANGE
    assert "configuration change" in exc_info.value.detail


def test_plan_applies_base_transform_for_bimanual():
    robot = FakeLeRobot(bimanual=True, dof=5)
    planner = LeRobotKinematicsPlanner(robot.arms, solvers=robot.kinematics)

    obs = robot.get_observation()
    q_left = [math.radians(obs[k]) for k in robot.arms["left"].resolved_observation_keys()]
    q_right = [math.radians(obs[k]) for k in robot.arms["right"].resolved_observation_keys()]
    left_pose = planner.forward_pose("left", q_left)
    right_pose = planner.forward_pose("right", q_right)

    assert left_pose.position[1] > 0.1
    assert right_pose.position[1] < -0.1
    assert left_pose.position[0] == pytest.approx(right_pose.position[0], abs=1e-6)


def test_unreachable_target_raises_plan_error():
    robot = FakeLeRobot(bimanual=False, dof=5)
    spec = robot.arms["right"]
    obs = robot.get_observation()
    q0 = [math.radians(obs[k]) for k in spec.resolved_observation_keys()]
    start = dict(zip(spec.arm_joints, q0, strict=True))
    planner = LeRobotKinematicsPlanner(robot.arms, solvers=robot.kinematics)

    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, Pose("world", (5.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), 0.02)
    assert exc_info.value.failure_code is FailureCode.UNREACHABLE


def test_realtime_move_paces_control_steps():
    robot = FakeLeRobot(bimanual=False, dof=5)
    backend = LeRobotArmBackend(
        robot, robot.arms, solvers=robot.kinematics, realtime=True, max_speed_rad_s=0.25
    )
    start_pose = backend.observe()["right"].pose
    target = _offset_pose(start_pose, dz=0.01)

    t0 = time.monotonic()
    outcome = backend.move_to("right", target, threading.Event())
    elapsed = time.monotonic() - t0

    assert outcome.failure_code is None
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
    robot = FakeLeRobot(bimanual=False, dof=5)
    bad_planner = ScriptedPlanner(JointTrajectory(("wrong_joint",), ((0.0,),), 0.02))
    backend = LeRobotArmBackend(
        robot,
        robot.arms,
        solvers=robot.kinematics,
        realtime=False,
        planner=bad_planner,
    )
    target = backend.observe()["right"].pose
    sent_before = len(robot.sent_actions)

    outcome = backend.move_to("right", target, threading.Event())
    assert outcome.failure_code is FailureCode.UNREACHABLE
    assert "expected" in (outcome.detail or "")
    assert bad_planner.calls == 1
    assert len(robot.sent_actions) == sent_before


def test_observe_does_not_wait_on_slow_planner():
    robot = FakeLeRobot(bimanual=False, dof=5)
    planning_started = threading.Event()
    allow_finish = threading.Event()

    class BlockingPlanner(Planner):
        def plan(self, hand, start, target, dt):
            del hand, start, target, dt
            planning_started.set()
            assert allow_finish.wait(timeout=2.0)
            raise PlanError(FailureCode.UNREACHABLE, "blocked")

    backend = LeRobotArmBackend(
        robot,
        robot.arms,
        solvers=robot.kinematics,
        realtime=False,
        planner=BlockingPlanner(),
    )
    target = backend.observe()["right"].pose
    result: dict[str, object] = {}

    def run_move() -> None:
        result["outcome"] = backend.move_to("right", target, threading.Event())

    worker = threading.Thread(target=run_move)
    worker.start()
    try:
        assert planning_started.wait(timeout=1.0)
        obs = backend.observe()
        assert "right" in obs
    finally:
        allow_finish.set()
        worker.join(timeout=2.0)

    assert result["outcome"].failure_code is FailureCode.UNREACHABLE  # type: ignore[union-attr]


def test_arm_spec_validation():
    with pytest.raises(ValueError, match="arm_joints"):
        ArmSpec(arm_joints=())
    with pytest.raises(ValueError, match="unique"):
        ArmSpec(arm_joints=("j1", "j1"))
    with pytest.raises(ValueError, match="joint_unit"):
        ArmSpec(arm_joints=("j1",), joint_unit="turns")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="base_transform"):
        ArmSpec(arm_joints=("j1",), base_transform=np.eye(3))
    with pytest.raises(ValueError, match="closed_threshold"):
        ArmSpec(arm_joints=("j1",), closed_threshold=98.0, open_threshold=95.0)
    with pytest.raises(ValueError, match="urdf_path"):
        LeRobotKinematicsPlanner({"right": ArmSpec(arm_joints=("j1",))})


def test_analytic_kinematics_validation():
    kin = AnalyticArmKinematics(dof=5)
    with pytest.raises(ValueError, match="expected 5"):
        kin.forward_kinematics([0.0, 0.0])
    with pytest.raises(ValueError, match="4x4"):
        kin.inverse_kinematics([0.0] * 5, np.eye(3))


def test_planner_checks_intermediate_ee_poses_against_configured_limits():
    robot = FakeLeRobot(bimanual=False, dof=5)
    spec = robot.arms["right"]
    obs = robot.get_observation()
    q0 = [math.radians(obs[k]) for k in spec.resolved_observation_keys()]
    start = dict(zip(spec.arm_joints, q0, strict=True))

    planner = LeRobotKinematicsPlanner(robot.arms, solvers=robot.kinematics)
    assert planner.path_check is PathCheck.EE_WORKSPACE
    start_pose = planner.forward_pose("right", q0)
    target = _offset_pose(start_pose, dx=0.02, dz=0.01)
    mid_x = start_pose.position[0] + 0.01
    mid_y = start_pose.position[1]
    mid_z = start_pose.position[2] + 0.005

    planner.set_limits(
        SafetyLimits(
            workspace=Workspace("world", (-0.5, -0.5, -0.2), (0.6, 0.5, 0.6)),
            keep_out_zones=(
                BoxZone(
                    "mid_barrier",
                    (mid_x - 0.003, mid_y - 0.1, mid_z - 0.1),
                    (mid_x + 0.003, mid_y + 0.1, mid_z + 0.1),
                ),
            ),
        )
    )
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, target, 0.02)
    assert exc_info.value.failure_code is FailureCode.OUT_OF_WORKSPACE
    assert "mid_barrier" in exc_info.value.detail


def test_planner_rejects_near_singularity_and_allows_escape():
    robot = FakeLeRobot(bimanual=False, dof=5)
    spec = robot.arms["right"]
    # Threshold above the fully extended elbow's min singular value, below bent elbow's.
    planner = LeRobotKinematicsPlanner(
        robot.arms, solvers=robot.kinematics, min_singular_value=0.12
    )
    bent_q = [0.0, -0.35, 0.70, 0.20, 0.0]
    straight_q = [0.0, 0.0, 0.0, 0.0, 0.0]

    # Stub IK to land exactly on the straight-arm singularity from a bent start.
    straight_pose = planner.forward_pose("right", straight_q)
    orig_ik = robot.kinematics["right"].inverse_kinematics

    robot.kinematics["right"].inverse_kinematics = (  # type: ignore[method-assign]
        lambda q0, target_matrix, **kw: list(straight_q)
    )
    with pytest.raises(PlanError) as exc_info:
        planner.plan(
            "right",
            dict(zip(spec.arm_joints, bent_q, strict=True)),
            straight_pose,
            0.02,
        )
    assert exc_info.value.failure_code is FailureCode.SINGULARITY

    # Escaping from the straight-arm singularity back to the bent posture succeeds.
    bent_pose = planner.forward_pose("right", bent_q)
    robot.kinematics["right"].inverse_kinematics = (  # type: ignore[method-assign]
        lambda q0, target_matrix, **kw: list(bent_q)
    )
    traj = planner.plan(
        "right",
        dict(zip(spec.arm_joints, straight_q, strict=True)),
        bent_pose,
        0.02,
    )
    assert traj.points

    # Re-commanding the current singular pose (zero motion) is allowed.
    robot.kinematics["right"].inverse_kinematics = (  # type: ignore[method-assign]
        lambda q0, target_matrix, **kw: list(straight_q)
    )
    noop = planner.plan(
        "right",
        dict(zip(spec.arm_joints, straight_q, strict=True)),
        straight_pose,
        0.02,
    )
    assert noop.points
    robot.kinematics["right"].inverse_kinematics = orig_ik  # type: ignore[method-assign]


def test_singularity_jacobian_falls_back_to_backward_difference_at_upper_joint_limit():
    robot = FakeLeRobot(bimanual=False, dof=5)
    spec = robot.arms["right"]
    q0 = [0.0, -0.35, 0.70, 0.20, 0.0]
    upper_limit = q0[0] + 0.02
    goal_q = list(q0)
    goal_q[0] = upper_limit

    solver = robot.kinematics["right"]
    orig_fk = solver.forward_kinematics
    target = LeRobotKinematicsPlanner(robot.arms, solvers=robot.kinematics).forward_pose(
        "right", goal_q
    )

    def limited_fk(q_rad):
        if q_rad[0] > upper_limit:
            raise ValueError("joint 0 exceeds upper limit")
        return orig_fk(q_rad)

    solver.forward_kinematics = limited_fk  # type: ignore[method-assign]
    solver.inverse_kinematics = lambda q, target_matrix, **kw: list(goal_q)  # type: ignore[method-assign]
    planner = LeRobotKinematicsPlanner(
        robot.arms, solvers=robot.kinematics, min_singular_value=0.05
    )
    traj = planner.plan("right", dict(zip(spec.arm_joints, q0, strict=True)), target, 0.02)
    assert traj.points


def test_singularity_check_inspects_bounded_interior_checkpoints():
    from a2a_robots.planning import sample_joint_progress_indices

    robot = FakeLeRobot(bimanual=False, dof=5)
    spec = robot.arms["right"]
    obs = robot.get_observation()
    q0 = [math.radians(obs[k]) for k in spec.resolved_observation_keys()]
    goal_q = list(q0)
    goal_q[0] += 0.8
    start = dict(zip(spec.arm_joints, q0, strict=True))

    solver = robot.kinematics["right"]
    orig_fk = solver.forward_kinematics
    fk_calls = 0

    def counting_fk(q_rad):
        nonlocal fk_calls
        fk_calls += 1
        return orig_fk(q_rad)

    planner_no_sing = LeRobotKinematicsPlanner(
        robot.arms, solvers=robot.kinematics, min_singular_value=None
    )
    target = planner_no_sing.forward_pose("right", goal_q)
    solver.inverse_kinematics = lambda q, target_matrix, **kw: list(goal_q)  # type: ignore[method-assign]
    solver.forward_kinematics = counting_fk  # type: ignore[method-assign]

    fk_calls = 0
    dry_run = planner_no_sing.plan("right", start, target, 0.02)
    baseline_fk_calls = fk_calls
    assert len(dry_run.points) > 150

    planner = LeRobotKinematicsPlanner(
        robot.arms, solvers=robot.kinematics, min_singular_value=0.05
    )
    fk_calls = 0
    traj = planner.plan("right", start, target, 0.02)
    assert traj.points
    # Bounded to at most 24 samples * (1 + 5) = 144 extra FK calls even on >150-point paths
    # (dense ~0.05 rad local sampling, vs >900 calls without a cap).
    assert fk_calls - baseline_fk_calls <= 144

    sample_indices = sample_joint_progress_indices(
        q0, dry_run.points, max_samples=24, step_rad=0.05
    )
    assert 10 <= len(sample_indices) <= 24
    interior = dry_run.points[sample_indices[0]]
    assert sample_indices[0] != len(dry_run.points) // 2

    orig_sigma_min = planner._sigma_min

    def sigma_with_interior_dip(hand, q_rad, *, include_orientation, eps=1e-4):
        if np.allclose(np.asarray(q_rad), np.asarray(interior), atol=1e-9):
            return 0.01
        return orig_sigma_min(hand, q_rad, include_orientation=include_orientation, eps=eps)

    planner._sigma_min = sigma_with_interior_dip  # type: ignore[method-assign]
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start, target, 0.02)
    assert exc_info.value.failure_code is FailureCode.SINGULARITY


def test_custom_tool_frame_offsets_observe_and_move_in_lerobot():
    robot_plain = FakeLeRobot(bimanual=False, dof=5)
    base_backend = LeRobotArmBackend(
        robot_plain, robot_plain.arms, solvers=robot_plain.kinematics, realtime=False
    )
    plain_pose = base_backend.observe()["right"].pose

    tip = ToolFrame("suction_tip", "gripper_frame_link", (0.0, 0.0, 0.05))
    robot = FakeLeRobot(bimanual=False, dof=5)
    base_spec = robot.arms["right"]
    arms_with_tip = {
        "right": ArmSpec(
            arm_joints=base_spec.arm_joints,
            action_keys=base_spec.action_keys,
            observation_keys=base_spec.observation_keys,
            gripper_action_key=base_spec.gripper_action_key,
            gripper_observation_key=base_spec.gripper_observation_key,
            joint_unit=base_spec.joint_unit,
            target_frame_name=base_spec.target_frame_name,
            tool_frame=tip,
            check_orientation=base_spec.check_orientation,
        )
    }
    backend = LeRobotArmBackend(robot, arms_with_tip, solvers=robot.kinematics, realtime=False)
    assert backend.controller_frames().active_tools == {"right": "suction_tip"}
    state = backend.observe()["right"]
    assert state.tool == "suction_tip"
    assert math.dist(state.pose.position, plain_pose.position) == pytest.approx(0.05, abs=1e-4)

    target = _offset_pose(state.pose, dz=0.01)
    assert backend.move_to("right", target, threading.Event()).failure_code is None
    assert pose_error(backend.observe()["right"].pose, target)[0] <= 0.005
