import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from a2a_robots import BoxZone, FailureCode, PathCheck, Pose, SafetyLimits, ToolFrame, Workspace
from a2a_robots.planning import JointTrajectory, PlanError, Planner
from a2a_robots_sharpa import Chain, MujocoPlanner, SharpaMujocoBackend, load_model

MINI = Path(__file__).with_name("mini_dual_hand.xml")
IDENTITY = (1.0, 0.0, 0.0, 0.0)
BASE = tuple(f"right_{j}_joint" for j in ("x", "y", "z", "roll", "pitch", "yaw"))
OBSTACLE = (0.03, 0.15, 0.05)  # in front of the right hand's palm and fingers
GRASPED = (0.035, 0.115)


def model(block=None):
    spec = mujoco.MjSpec.from_file(str(MINI))
    if block is not None:
        geom = spec.worldbody.add_geom()
        geom.name = "block"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [0.005, 0.03, 0.015]
        geom.pos = list(block)
    return load_model(spec)


def position(b: SharpaMujocoBackend, hand: str = "right") -> np.ndarray:
    return np.array(b.observe()[hand].pose.position)


def start(m: mujoco.MjModel) -> dict[str, float]:
    return {name: 0.0 for name in BASE}


def test_plan_is_speed_limited_and_ends_at_the_target():
    m = model()
    planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE)}, max_speed_m_s=0.05)
    trajectory = planner.plan("right", start(m), Pose("world", (0.02, 0.15, 0.0), IDENTITY), 0.02)

    assert trajectory.joints == BASE
    assert trajectory.dt == 0.02
    xs = [0.0] + [point[0] for point in trajectory.points]
    assert xs[-1] == pytest.approx(0.02, abs=1e-4)
    assert max(abs(b - a) for a, b in zip(xs, xs[1:], strict=False)) / 0.02 <= 0.05 * 1.01
    assert len(trajectory.points) * 0.02 >= 0.02 / 0.05


def test_path_through_an_obstacle_is_refused_before_anything_moves():
    b = SharpaMujocoBackend(model(OBSTACLE), realtime=False)
    before = position(b)

    outcome = b.move_to("right", Pose("world", (0.05, 0.15, 0.0), IDENTITY), threading.Event())

    assert outcome.failure_code is FailureCode.COLLISION
    assert outcome.detail == "the path collides with block"
    assert position(b) == pytest.approx(before)


def test_the_other_hand_is_an_obstacle():
    b = SharpaMujocoBackend(model(), realtime=False)
    outcome = b.move_to("left", Pose("world", (0.0, 0.12, 0.0), IDENTITY), threading.Event())
    assert outcome.failure_code is FailureCode.COLLISION
    assert "right_palm" in outcome.detail


def test_a_clear_path_beside_an_obstacle_is_allowed():
    b = SharpaMujocoBackend(model(OBSTACLE), realtime=False)
    outcome = b.move_to("right", Pose("world", (0.0, 0.15, 0.01), IDENTITY), threading.Event())
    assert outcome.failure_code is None


def test_an_object_the_hand_already_touches_is_not_an_obstacle():
    b = SharpaMujocoBackend(model((GRASPED[0], 0.15, GRASPED[1])), realtime=False)
    assert b.close("right", threading.Event()).failure_code is None
    assert b.observe()["right"].held
    planner = MujocoPlanner(b._model, {"right": Chain("right_hand_C_MC", BASE)})
    planner.set_scene(b._data.qpos)
    current = {name: float(b._data.joint(name).qpos[0]) for name in BASE}

    trajectory = planner.plan("right", current, Pose("world", (0.0, 0.15, 0.005), IDENTITY), 0.02)

    assert trajectory.points


def test_move_streams_the_trajectory_in_real_time():
    b = SharpaMujocoBackend(model(), realtime=True)
    t0 = time.monotonic()
    outcome = b.move_to("right", Pose("world", (0.01, 0.15, 0.0), IDENTITY), threading.Event())
    assert outcome.failure_code is None
    # 1 cm at 5 cm/s with minimum-jerk timing takes at least 0.375 s.
    assert time.monotonic() - t0 >= 0.37


class Scripted(Planner):
    def __init__(self, result):
        self.result = result
        self.calls = []

    def plan(self, hand, start, target, dt):
        self.calls.append((hand, dict(start), target, dt))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_a_custom_planner_is_used_and_its_trajectory_is_executed():
    points = tuple((0.002 * i, 0.0, 0.0, 0.0, 0.0, 0.0) for i in range(1, 6))
    planner = Scripted(JointTrajectory(BASE, points, 0.02))
    b = SharpaMujocoBackend(model(), realtime=False, planner=planner)

    outcome = b.move_to("right", Pose("world", (0.01, 0.15, 0.0), IDENTITY), threading.Event())

    assert outcome.failure_code is None
    hand, current, _, dt = planner.calls[0]
    assert hand == "right" and dt == pytest.approx(0.02)
    assert current["right_y_joint"] == pytest.approx(0.0)
    assert position(b) == pytest.approx((0.01, 0.15, 0.0), abs=0.002)


def test_a_plan_error_becomes_the_skill_outcome():
    planner = Scripted(PlanError(FailureCode.UNREACHABLE, "no path"))
    b = SharpaMujocoBackend(model(), realtime=False, planner=planner)
    outcome = b.move_to("right", Pose("world", (0.01, 0.15, 0.0), IDENTITY), threading.Event())
    assert (outcome.failure_code, outcome.detail) == (FailureCode.UNREACHABLE, "no path")


def test_a_trajectory_for_other_joints_is_rejected():
    planner = Scripted(JointTrajectory(("other",), ((0.0,),), 0.02))
    b = SharpaMujocoBackend(model(), realtime=False, planner=planner)
    with pytest.raises(ValueError, match="planner returned joints"):
        b.move_to("right", Pose("world", (0.01, 0.15, 0.0), IDENTITY), threading.Event())


def test_mujoco_planner_reports_collision_path_check():
    m = model()
    planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE)})
    assert planner.path_check is PathCheck.COLLISION


def test_plan_path_chains_waypoints_with_optional_blending():
    m = model()
    planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE)}, max_speed_m_s=0.05)
    waypoints = [
        Pose("world", (0.04, 0.15, 0.0), IDENTITY),
        Pose("world", (0.04, 0.15, 0.005), IDENTITY),
        Pose("world", (0.04, 0.15, 0.045), IDENTITY),
    ]
    unblended = planner.plan_path("right", start(m), waypoints, 0.02, blend_radius_m=0.0)
    blended = planner.plan_path("right", start(m), waypoints, 0.02, blend_radius_m=0.01)

    assert unblended.points[-1] == pytest.approx(blended.points[-1], abs=1e-5)
    assert len(blended.points) < len(unblended.points)
    prev = (0.0,) * 6
    for point in blended.points:
        for i in range(3):
            assert abs(point[i] - prev[i]) / 0.02 <= 0.05 * 1.01
        prev = point


def test_move_path_refuses_later_colliding_segment_before_anything_moves():
    b = SharpaMujocoBackend(model(OBSTACLE), realtime=False)
    before = position(b)
    waypoints = [
        Pose("world", (0.0, 0.15, 0.01), IDENTITY),  # clear
        Pose("world", (0.05, 0.15, 0.0), IDENTITY),  # collides with block
    ]

    outcome = b.move_path("right", waypoints, threading.Event())

    assert outcome.failure_code is FailureCode.COLLISION
    assert "block" in (outcome.detail or "")
    assert position(b) == pytest.approx(before)


def test_plan_checks_configured_keep_out_zone_along_intermediate_points():
    m = model()
    limits = SafetyLimits(
        workspace=Workspace("world", (-0.3, -0.5, -0.3), (0.3, 0.5, 0.3)),
        keep_out_zones=(BoxZone("pillar", (0.008, 0.14, -0.01), (0.012, 0.16, 0.01)),),
    )
    planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE)}, limits=limits)
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", start(m), Pose("world", (0.02, 0.15, 0.0), IDENTITY), 0.02)
    assert exc_info.value.failure_code is FailureCode.OUT_OF_WORKSPACE
    assert "pillar" in exc_info.value.detail


def _pitch_quat(angle: float) -> tuple[float, float, float, float]:
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 1.0, 0.0]), angle)
    return tuple(float(v) for v in quat)  # type: ignore[return-value]


def _yaw_quat(angle: float) -> tuple[float, float, float, float]:
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 0.0, 1.0]), angle)
    return tuple(float(v) for v in quat)  # type: ignore[return-value]


def test_plan_path_rejects_mid_segment_gimbal_lock_singularity():
    """Start and goal are non-singular, but the path between them crosses pitch=pi/2."""
    m = model()
    planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE)}, min_singular_value=0.05)
    q0 = start(m)
    q0["right_pitch_joint"] = 1.0
    # Target pitch=2.1 rad is non-singular on its own, but crosses pitch=pi/2 (~1.5708).
    target = Pose("world", (0.0, 0.15, 0.0), _pitch_quat(2.1))
    with pytest.raises(PlanError) as exc_info:
        planner.plan_path("right", q0, [target], 0.02)
    assert exc_info.value.failure_code is FailureCode.SINGULARITY


def test_escape_move_from_near_singularity_is_allowed_while_deepening_is_refused():
    m = model()
    planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE)}, min_singular_value=0.05)
    near_singular = start(m)
    near_singular["right_pitch_joint"] = 1.54  # sigma_min ~ 0.022 < 0.05

    # Moving deeper toward pi/2 (~1.5708) is refused.
    deeper = Pose("world", (0.0, 0.15, 0.0), _pitch_quat(1.565))
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", near_singular, deeper, 0.02)
    assert exc_info.value.failure_code is FailureCode.SINGULARITY

    # Moving strictly away from the singularity is allowed, even in a small bounded step
    # whose endpoint is still inside the threshold band.
    small_escape = Pose("world", (0.0, 0.15, 0.0), _pitch_quat(1.52))
    traj = planner.plan("right", near_singular, small_escape, 0.02)
    assert traj.points

    # Re-commanding the current singular pose (zero motion) is allowed, while moving
    # sideways along the singularity without improving conditioning is still refused.
    same_pose = Pose("world", (0.0, 0.15, 0.0), _pitch_quat(1.54))
    noop = planner.plan("right", near_singular, same_pose, 0.02)
    assert noop.points

    sideways = Pose("world", (0.02, 0.15, 0.0), _pitch_quat(1.54))
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", near_singular, sideways, 0.02)
    assert exc_info.value.failure_code is FailureCode.SINGULARITY


def test_large_hinge_jump_raises_configuration_change():
    m = model()
    planner = MujocoPlanner(
        m,
        {"right": Chain("right_hand_C_MC", BASE)},
        max_joint_delta_rad=0.2,
        cartesian_check_step_rad=1.0,
    )
    q0 = start(m)
    # Single sub-step requires a 0.5 rad hinge jump (> max_joint_delta_rad=0.2).
    target = Pose("world", (0.0, 0.15, 0.0), _yaw_quat(0.5))
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", q0, target, 0.02)
    assert exc_info.value.failure_code is FailureCode.CONFIGURATION_CHANGE


def test_joint_limit_clipped_stall_near_singularity_reports_unreachable():
    """A target just beyond a joint limit must report UNREACHABLE even near gimbal lock."""
    m = model()
    planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE)}, min_singular_value=0.05)
    near_limit_and_singular = start(m)
    near_limit_and_singular["right_x_joint"] = 1.995  # right_x_joint range is [-2, 2]
    near_limit_and_singular["right_pitch_joint"] = 1.54  # sigma_min < 0.05

    # 1 cm beyond upper x limit (pos_err = 0.01 < 0.02), while near pitch=pi/2.
    past_limit = Pose("world", (2.01, 0.15, 0.0), _pitch_quat(1.54))
    with pytest.raises(PlanError) as exc_info:
        planner.plan("right", near_limit_and_singular, past_limit, 0.02)
    assert exc_info.value.failure_code is FailureCode.UNREACHABLE


def test_tcp_jacobian_and_sigma_min_reflect_tool_offset():
    m = model()
    tool = ToolFrame("probe", "right_hand_C_MC", (0.05, -0.08, 0.40), _pitch_quat(0.5))
    body_planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE)})
    tcp_planner = MujocoPlanner(m, {"right": Chain("right_hand_C_MC", BASE, tool_frame=tool)})
    body_chain = body_planner._chains["right"]
    tcp_chain = tcp_planner._chains["right"]

    q = np.array([0.0, 0.0, 0.0, 0.4, 0.7, -0.3])
    body_planner._data.qpos[body_chain.qpos] = q
    mujoco.mj_kinematics(m, body_planner._data)
    mujoco.mj_comPos(m, body_planner._data)
    tcp_planner._data.qpos[tcp_chain.qpos] = q
    mujoco.mj_kinematics(m, tcp_planner._data)
    mujoco.mj_comPos(m, tcp_planner._data)

    jac_tcp = tcp_planner._jacobian(tcp_chain)
    # Verify TCP Jacobian matches finite-differencing the TCP pose in world frame.
    eps = 1e-6
    p0, quat0 = tcp_planner._tcp_transform(tcp_chain)
    p0_arr = np.asarray(p0, dtype=float)
    quat0_arr = np.asarray(quat0, dtype=float)
    jac_fd = np.zeros((6, 6))
    for j in range(6):
        q_step = q.copy()
        q_step[j] += eps
        tcp_planner._data.qpos[tcp_chain.qpos] = q_step
        mujoco.mj_kinematics(m, tcp_planner._data)
        mujoco.mj_comPos(m, tcp_planner._data)
        p1, quat1 = tcp_planner._tcp_transform(tcp_chain)
        jac_fd[:3, j] = (np.asarray(p1, dtype=float) - p0_arr) / eps
        local_w = np.zeros(3)
        world_w = np.zeros(3)
        mujoco.mju_subQuat(local_w, np.asarray(quat1, dtype=float), quat0_arr)
        mujoco.mju_rotVecQuat(world_w, local_w, quat0_arr)
        jac_fd[3:6, j] = world_w / eps

    assert np.allclose(jac_tcp, jac_fd, atol=1e-5)

    tcp_planner._data.qpos[tcp_chain.qpos] = q
    mujoco.mj_kinematics(m, tcp_planner._data)
    mujoco.mj_comPos(m, tcp_planner._data)
    sigma_body = body_planner._sigma_min(body_chain)
    sigma_tcp = tcp_planner._sigma_min(tcp_chain)
    assert sigma_tcp != pytest.approx(sigma_body, rel=1e-2)

    # Also verify DLS IK with a non-identity translated+rotated tool converges cleanly.
    q_start = start(m)
    tcp_planner._data.qpos[tcp_chain.qpos] = np.array([q_start[j] for j in BASE])
    mujoco.mj_kinematics(m, tcp_planner._data)
    mujoco.mj_comPos(m, tcp_planner._data)
    start_tcp = tcp_planner._tcp_pose(tcp_chain, "world")
    target = Pose(
        "world",
        (start_tcp.position[0] + 0.02, start_tcp.position[1] - 0.01, start_tcp.position[2] + 0.02),
        _pitch_quat(0.7),
    )
    traj = tcp_planner.plan("right", q_start, target, 0.02)
    tcp_planner._data.qpos[tcp_chain.qpos] = traj.points[-1]
    mujoco.mj_kinematics(m, tcp_planner._data)
    mujoco.mj_comPos(m, tcp_planner._data)
    reached = tcp_planner._tcp_pose(tcp_chain, "world")
    assert reached.position == pytest.approx(target.position, abs=1e-4)
    dot = abs(sum(a * b for a, b in zip(reached.orientation, target.orientation, strict=True)))
    assert dot == pytest.approx(1.0, abs=1e-4)
