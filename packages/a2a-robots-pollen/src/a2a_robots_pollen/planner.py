"""Joint-space trajectory planner for Pollen Robotics Reachy 2 arms."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from a2a_robots import FailureCode, PathCheck, Pose, SafetyLimits, ToolFrame
from a2a_robots.planning import (
    JointTrajectory,
    PlanError,
    Planner,
    interpolate,
    sample_joint_progress_indices,
)

ARM_JOINTS: tuple[str, ...] = (
    "shoulder_pitch",
    "shoulder_roll",
    "elbow_yaw",
    "elbow_pitch",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)


def hand_joints(hand: str) -> tuple[str, ...]:
    """Return the canonical ordered 7-DoF joint names for a Reachy 2 arm."""
    return tuple(f"{hand}_{joint}" for joint in ARM_JOINTS)


def tool_frame_to_matrix(tool: ToolFrame) -> np.ndarray:
    """Convert a ``ToolFrame`` TCP offset into a 4x4 homogeneous transform."""
    return pose_to_matrix(Pose(tool.mount_frame, tool.position, tool.orientation))


def pose_to_matrix(pose: Pose) -> np.ndarray:
    """Convert an ``a2a_robots.Pose`` into a 4x4 homogeneous transform."""
    w, x, y, z = (float(v) for v in pose.orientation)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0.0:
        raise ValueError("quaternion cannot be zero")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = 1.0 - 2.0 * (yy + zz)
    mat[0, 1] = 2.0 * (xy - wz)
    mat[0, 2] = 2.0 * (xz + wy)
    mat[1, 0] = 2.0 * (xy + wz)
    mat[1, 1] = 1.0 - 2.0 * (xx + zz)
    mat[1, 2] = 2.0 * (yz - wx)
    mat[2, 0] = 2.0 * (xz - wy)
    mat[2, 1] = 2.0 * (yz + wx)
    mat[2, 2] = 1.0 - 2.0 * (xx + yy)
    mat[:3, 3] = [float(v) for v in pose.position]
    return mat


def _rotation_matrix_to_quaternion(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a canonical unit quaternion (w, x, y, z)."""
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (float(rot[2, 1]) - float(rot[1, 2])) / s
        y = (float(rot[0, 2]) - float(rot[2, 0])) / s
        z = (float(rot[1, 0]) - float(rot[0, 1])) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + float(rot[0, 0]) - float(rot[1, 1]) - float(rot[2, 2])) * 2.0
        w = (float(rot[2, 1]) - float(rot[1, 2])) / s
        x = 0.25 * s
        y = (float(rot[0, 1]) + float(rot[1, 0])) / s
        z = (float(rot[0, 2]) + float(rot[2, 0])) / s
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + float(rot[1, 1]) - float(rot[0, 0]) - float(rot[2, 2])) * 2.0
        w = (float(rot[0, 2]) - float(rot[2, 0])) / s
        x = (float(rot[0, 1]) + float(rot[1, 0])) / s
        y = 0.25 * s
        z = (float(rot[1, 2]) + float(rot[2, 1])) / s
    else:
        s = math.sqrt(1.0 + float(rot[2, 2]) - float(rot[0, 0]) - float(rot[1, 1])) * 2.0
        w = (float(rot[1, 0]) - float(rot[0, 1])) / s
        x = (float(rot[0, 2]) + float(rot[2, 0])) / s
        y = (float(rot[1, 2]) + float(rot[2, 1])) / s
        z = 0.25 * s

    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    return (round(w, 6), round(x, 6), round(y, 6), round(z, 6))


def matrix_to_pose(matrix: np.ndarray, frame: str) -> Pose:
    """Convert a 4x4 homogeneous transform into an ``a2a_robots.Pose``."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"expected a 4x4 transform matrix, got shape {mat.shape}")
    pos = (round(float(mat[0, 3]), 6), round(float(mat[1, 3]), 6), round(float(mat[2, 3]), 6))
    quat = _rotation_matrix_to_quaternion(mat[:3, :3])
    return Pose(frame, pos, quat)


def pose_error(a: Pose, b: Pose) -> tuple[float, float]:
    """Return ``(position_error_m, orientation_error_rad)`` between two poses."""
    dx = float(a.position[0]) - float(b.position[0])
    dy = float(a.position[1]) - float(b.position[1])
    dz = float(a.position[2]) - float(b.position[2])
    pos_err = math.sqrt(dx * dx + dy * dy + dz * dz)

    dot = sum(float(x) * float(y) for x, y in zip(a.orientation, b.orientation, strict=True))
    dot = min(1.0, abs(dot))
    ori_err = 2.0 * math.acos(dot)
    return pos_err, ori_err


class Reachy2Planner(Planner):
    """Joint-space planner backed by a Reachy 2 arm's kinematics model."""

    def __init__(
        self,
        arms: Mapping[str, Any],
        *,
        frame: str = "world",
        max_speed_rad_s: float = 0.25,
        max_joint_delta_rad: float = 1.0,
        min_singular_value: float | None = 1e-3,
        position_tolerance_m: float = 0.005,
        orientation_tolerance_rad: float = 0.05,
        tools: Mapping[str, ToolFrame] | None = None,
        limits: SafetyLimits | None = None,
    ) -> None:
        """``max_joint_delta_rad`` rejects IK solutions that jump farther than this
        on any joint from the start configuration. Adapter Cartesian step limits do
        not bound joint travel, so without this an elbow flip or wrist wrap for a
        small pose step would stream a long arc with ``check_positions=False``.

        ``min_singular_value`` guards the smallest singular value of the 6x7
        finite-difference geometric Jacobian, which mixes translational (m/rad)
        and rotational (rad/rad) rows and therefore scales with arm link length
        (default ``1e-3`` for Reachy 2; pass ``None`` to disable)."""
        if max_speed_rad_s <= 0.0:
            raise ValueError("max_speed_rad_s must be positive")
        if max_joint_delta_rad <= 0.0:
            raise ValueError("max_joint_delta_rad must be positive")
        if min_singular_value is not None and min_singular_value <= 0.0:
            raise ValueError("min_singular_value must be positive")
        self._arms = dict(arms)
        self._frame = frame
        self._max_speed_rad_s = max_speed_rad_s
        self._max_joint_delta_rad = max_joint_delta_rad
        self._min_singular_value = min_singular_value
        self._position_tolerance_m = position_tolerance_m
        self._orientation_tolerance_rad = orientation_tolerance_rad
        provided_tools = dict(tools or {})
        self._tool_transforms: dict[str, np.ndarray] = {}
        self._inv_tool_transforms: dict[str, np.ndarray] = {}
        for hand in self._arms:
            if hand in provided_tools:
                tf = tool_frame_to_matrix(provided_tools[hand])
            else:
                tf = np.eye(4, dtype=np.float64)
            self._tool_transforms[hand] = tf
            self._inv_tool_transforms[hand] = np.linalg.inv(tf)
        self._limits = limits

    @property
    def path_check(self) -> PathCheck:
        return PathCheck.EE_WORKSPACE

    def set_limits(self, limits: SafetyLimits | None) -> None:
        """Configure effective workspace/zone and speed limits checked along planned paths."""
        self._limits = limits

    def plan(
        self,
        hand: str,
        start: Mapping[str, float],
        target: Pose,
        dt: float,
    ) -> JointTrajectory:
        arm = self._arms.get(hand)
        if arm is None:
            raise PlanError(FailureCode.UNREACHABLE, f"unknown hand {hand!r}")

        joints = hand_joints(hand)
        q0 = [float(start[name]) for name in joints]
        tool_tf = self._tool_transforms[hand]
        target_matrix = pose_to_matrix(target) @ self._inv_tool_transforms[hand]

        try:
            solution = arm.inverse_kinematics(target_matrix, q0=q0, degrees=False)
            goal = [float(value) for value in solution]
            if len(goal) != len(joints):
                raise PlanError(
                    FailureCode.UNREACHABLE, "inverse kinematics returned wrong joint count"
                )
            # Always pass explicit 7-element joint angles in radians because
            # reachy2-sdk 1.0.15 has a bug when forward_kinematics() reads present state.
            fk_matrix = (
                np.asarray(arm.forward_kinematics(goal, degrees=False), dtype=np.float64) @ tool_tf
            )
        except (ValueError, RuntimeError) as exc:
            raise PlanError(
                FailureCode.UNREACHABLE, "no joint solution reaches the target"
            ) from exc

        reached = matrix_to_pose(fk_matrix, target.frame or self._frame)
        pos_err, ori_err = pose_error(reached, target)
        if pos_err > self._position_tolerance_m or ori_err > self._orientation_tolerance_rad:
            raise PlanError(FailureCode.UNREACHABLE, "no joint solution reaches the target")

        for start_q, goal_q in zip(q0, goal, strict=True):
            if abs(goal_q - start_q) > self._max_joint_delta_rad:
                raise PlanError(
                    FailureCode.CONFIGURATION_CHANGE,
                    "joint solution requires a configuration change (joint step too large)",
                )

        max_speed = self._max_speed_rad_s
        if self._limits is not None and self._limits.max_speed_rad_s is not None:
            max_speed = min(max_speed, self._limits.max_speed_rad_s)
        speeds = [max_speed] * len(joints)
        points = interpolate(q0, goal, speeds, dt)
        if self._min_singular_value is not None:
            self._check_path_singularities(arm, q0, points, tool_tf)
        if self._limits is not None and self._limits.workspace is not None:
            frame = target.frame or self._frame
            for point in points:
                pt_matrix = (
                    np.asarray(arm.forward_kinematics(list(point), degrees=False), dtype=np.float64)
                    @ tool_tf
                )
                refusal = self._limits.check_pose(matrix_to_pose(pt_matrix, frame))
                if refusal is not None:
                    raise PlanError(
                        refusal[0], f"planned trajectory leaves safe workspace: {refusal[1]}"
                    )
        return JointTrajectory(joints, tuple(points), dt)

    @staticmethod
    def _sigma_min(
        arm: Any, q_rad: Sequence[float], tool_tf: np.ndarray, *, eps: float = 1e-4
    ) -> float:
        try:
            t0 = (
                np.asarray(arm.forward_kinematics(list(q_rad), degrees=False), dtype=np.float64)
                @ tool_tf
            )
        except (ValueError, RuntimeError) as exc:
            raise PlanError(
                FailureCode.UNREACHABLE, "forward kinematics failed during singularity check"
            ) from exc
        p0 = t0[:3, 3]
        r0 = t0[:3, :3]
        n = len(q_rad)
        jac = np.zeros((6, n), dtype=np.float64)
        for j in range(n):
            q_step = [float(v) for v in q_rad]
            q_step[j] += eps
            sign = 1.0
            try:
                t1 = (
                    np.asarray(arm.forward_kinematics(q_step, degrees=False), dtype=np.float64)
                    @ tool_tf
                )
            except (ValueError, RuntimeError):
                q_step[j] = float(q_rad[j]) - eps
                sign = -1.0
                try:
                    t1 = (
                        np.asarray(arm.forward_kinematics(q_step, degrees=False), dtype=np.float64)
                        @ tool_tf
                    )
                except (ValueError, RuntimeError) as exc:
                    raise PlanError(
                        FailureCode.UNREACHABLE,
                        "forward kinematics failed during singularity check",
                    ) from exc
            jac[:3, j] = sign * (t1[:3, 3] - p0) / eps
            dr = (t1[:3, :3] @ r0.T) if sign > 0.0 else (r0 @ t1[:3, :3].T)
            jac[3:6, j] = (
                0.5
                * np.array(
                    [dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]],
                    dtype=np.float64,
                )
                / eps
            )
        return float(np.linalg.svd(jac, compute_uv=False)[-1])

    def _check_path_singularities(
        self,
        arm: Any,
        q0: Sequence[float],
        points: Sequence[tuple[float, ...]],
        tool_tf: np.ndarray,
    ) -> None:
        threshold = self._min_singular_value
        assert threshold is not None
        # Zero-motion no-ops (re-commanding the current singular pose) do not move
        # joints or worsen conditioning; allow them while still refusing non-zero
        # sideways moves that remain near a singularity.
        if all(
            max((abs(b - a) for a, b in zip(q0, pt, strict=True)), default=0.0) <= 1e-4
            for pt in points
        ):
            return
        # Keep gRPC forward_kinematics RPC count bounded: sample evenly in joint
        # progress (at most 5 checkpoints, ~0.2 rad spacing, ending at the goal)
        # and evaluate q0 lazily only if any sample falls below threshold.
        # Note: discrete sampling caps RPC latency at <=40 calls but can step
        # over very narrow singular bands between checkpoints.
        sample_indices = sample_joint_progress_indices(q0, points, max_samples=5, step_rad=0.2)
        sigmas = [self._sigma_min(arm, points[i], tool_tf) for i in sample_indices]
        if all(s >= threshold for s in sigmas):
            return
        sigma_start = self._sigma_min(arm, q0, tool_tf)
        escaped = sigma_start >= threshold
        for idx, sigma in enumerate(sigmas):
            is_final = idx == len(sigmas) - 1
            if escaped:
                if sigma < threshold:
                    raise PlanError(
                        FailureCode.SINGULARITY,
                        f"planned path passes too close to a kinematic singularity "
                        f"(min singular value {sigma:.4f} < {threshold})",
                    )
            else:
                if sigma < sigma_start - 1e-6:
                    raise PlanError(
                        FailureCode.SINGULARITY,
                        f"planned path moves deeper into a kinematic singularity "
                        f"(min singular value {sigma:.4f} < {sigma_start:.4f})",
                    )
                if sigma >= threshold:
                    escaped = True
                elif is_final and sigma <= sigma_start + 1e-6:
                    raise PlanError(
                        FailureCode.SINGULARITY,
                        f"target remains near a kinematic singularity "
                        f"(min singular value {sigma:.4f} < {threshold})",
                    )
