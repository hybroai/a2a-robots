"""A joint-space planner that uses a MuJoCo model of the robot and its scene.

For each hand it knows a chain: the joints that carry the hand and the body
whose pose ``move_to`` / ``move_path`` targets. It solves inverse kinematics,
interpolates (and optionally blends) in joint space, checks workspace/zone
limits when configured, and rejects any path on which the hand would hit
something. Objects the hand already touches at the start (such as one it holds)
are not obstacles.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from a2a_robots import FailureCode, PathCheck, Pose, SafetyLimits, ToolFrame
from a2a_robots.frames import compose_transform
from a2a_robots.planning import JointTrajectory, PlanError, Planner, interpolate


@dataclass(frozen=True, slots=True)
class Chain:
    """``joints`` move ``body``; ``move_to`` targets the pose of ``body`` (or ``tool_frame`` TCP).

    Six joints reach any nearby pose; a seven-joint arm works too.
    """

    body: str
    joints: tuple[str, ...]
    tool_frame: ToolFrame | None = None


@dataclass(frozen=True, slots=True)
class _Chain:
    joints: tuple[str, ...]
    body: int
    qpos: np.ndarray
    dofs: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    slide: np.ndarray
    max_speeds: np.ndarray
    geoms: frozenset[int]
    tool_pos: tuple[float, float, float]
    tool_quat: tuple[float, float, float, float]


class MujocoPlanner(Planner):
    def __init__(
        self,
        model: mujoco.MjModel,
        chains: Mapping[str, Chain],
        *,
        max_speed_m_s: float = 0.05,
        max_speed_rad_s: float = 0.5,
        penetration_m: float = 1e-3,
        max_joint_delta_rad: float | None = 1.0,
        min_singular_value: float | None = 1e-2,
        cartesian_check_step_m: float = 0.05,
        cartesian_check_step_rad: float = 0.2,
        limits: SafetyLimits | None = None,
    ) -> None:
        """``max_speed_*`` cap slide and hinge joint speeds along the path.
        A contact deeper than ``penetration_m`` counts as a collision.
        ``max_joint_delta_rad`` rejects per-substep hinge jumps (configuration flips),
        and ``min_singular_value`` guards the smallest singular value of the 6xN
        geometric Jacobian, which mixes linear (m/m or m/rad) and angular
        (rad/rad) rows (default ``1e-2`` suits the unit-scale floating base near
        Euler gimbal lock; pass ``None`` to disable)."""
        if max_joint_delta_rad is not None and max_joint_delta_rad <= 0.0:
            raise ValueError("max_joint_delta_rad must be positive")
        if min_singular_value is not None and min_singular_value <= 0.0:
            raise ValueError("min_singular_value must be positive")
        if cartesian_check_step_m <= 0.0 or cartesian_check_step_rad <= 0.0:
            raise ValueError("cartesian_check_step_m and cartesian_check_step_rad must be positive")
        self._model = model
        self._data = mujoco.MjData(model)
        self._penetration = penetration_m
        self._max_joint_delta_rad = max_joint_delta_rad
        self._min_singular_value = min_singular_value
        self._cartesian_check_step_m = cartesian_check_step_m
        self._cartesian_check_step_rad = cartesian_check_step_rad
        self._limits = limits
        self._chains = {
            hand: self._index(chain, max_speed_m_s, max_speed_rad_s)
            for hand, chain in chains.items()
        }

    @property
    def path_check(self) -> PathCheck:
        return PathCheck.COLLISION

    def set_scene(self, qpos: Sequence[float]) -> None:
        """Copy the full simulator state the next plan checks collisions against."""
        self._data.qpos[:] = qpos

    def set_limits(self, limits: SafetyLimits | None) -> None:
        """Configure effective workspace/zone and speed limits checked along planned paths."""
        self._limits = limits

    def plan(
        self, hand: str, start: Mapping[str, float], target: Pose, dt: float
    ) -> JointTrajectory:
        return self.plan_path(hand, start, (target,), dt)

    def plan_path(
        self,
        hand: str,
        start: Mapping[str, float],
        waypoints: Sequence[Pose],
        dt: float,
        *,
        blend_radius_m: float = 0.0,
        speed_scale: float = 1.0,
    ) -> JointTrajectory:
        if not waypoints:
            raise PlanError(FailureCode.UNREACHABLE, "waypoints must not be empty")
        if not (0.0 < speed_scale <= 1.0):
            raise ValueError("speed_scale must be in (0, 1]")
        if blend_radius_m < 0.0:
            raise ValueError("blend_radius_m must be non-negative")

        chain = self._chains[hand]
        data = self._data
        q0 = np.array([start[name] for name in chain.joints], dtype=float)
        data.qpos[chain.qpos] = q0
        mujoco.mj_kinematics(self._model, data)
        mujoco.mj_comPos(self._model, data)
        start_frame = waypoints[0].frame
        prev_pose = self._tcp_pose(chain, start_frame)
        sigma_start = self._sigma_min(chain) if self._min_singular_value is not None else None
        escaped = (
            sigma_start is None
            or self._min_singular_value is None
            or sigma_start >= self._min_singular_value
        )

        goals: list[np.ndarray] = []
        prev_q = q0.copy()
        max_substep_travel = 0.0
        for index, waypoint in enumerate(waypoints):
            prefix = f"waypoint {index}: " if len(waypoints) > 1 else ""
            samples = _sample_segment(
                prev_pose,
                waypoint,
                self._cartesian_check_step_m,
                self._cartesian_check_step_rad,
            )
            sample_q = prev_q
            for sample_idx, sample_pose in enumerate(samples):
                is_final_goal = index == len(waypoints) - 1 and sample_idx == len(samples) - 1
                data.qpos[chain.qpos] = sample_q
                solved, pos_err, clipped = self._solve(chain, sample_pose)
                if solved is None:
                    # Primary singularity detection runs on sigma_min along every
                    # solved substep and trajectory point; only classify a DLS
                    # stall as SINGULARITY when joints did not clip against limits.
                    if (
                        not clipped
                        and self._min_singular_value is not None
                        and pos_err < 0.02
                        and self._sigma_min(chain) < self._min_singular_value
                    ):
                        raise PlanError(
                            FailureCode.SINGULARITY,
                            f"{prefix}path stalls near a kinematic singularity",
                        )
                    raise PlanError(
                        FailureCode.UNREACHABLE, f"{prefix}no joint solution reaches the target"
                    )
                if self._max_joint_delta_rad is not None and np.any(~chain.slide):
                    hinge_delta = float(
                        np.max(np.abs(solved[~chain.slide] - sample_q[~chain.slide]))
                    )
                    if hinge_delta > self._max_joint_delta_rad:
                        raise PlanError(
                            FailureCode.CONFIGURATION_CHANGE,
                            f"{prefix}path requires a configuration change "
                            f"(joint step {hinge_delta:.3f} rad exceeds "
                            f"max_joint_delta_rad {self._max_joint_delta_rad})",
                        )
                max_substep_travel = max(max_substep_travel, float(np.max(np.abs(solved - q0))))
                if self._min_singular_value is not None and sigma_start is not None:
                    data.qpos[chain.qpos] = solved
                    mujoco.mj_kinematics(self._model, data)
                    mujoco.mj_comPos(self._model, data)
                    sigma = self._sigma_min(chain)
                    escaped = self._check_singularity(
                        sigma,
                        sigma_start,
                        escaped,
                        is_final_goal,
                        prefix,
                        require_improvement=max_substep_travel > 1e-4,
                    )
                sample_q = solved
            goals.append(sample_q)
            prev_q = sample_q
            prev_pose = waypoint

        speeds = self._effective_speeds(chain, speed_scale)
        segments: list[list[tuple[float, ...]]] = []
        prev = q0
        for goal in goals:
            segments.append(interpolate(prev, goal, speeds, dt))
            prev = goal
        points = _blend_segments(q0, segments, blend_radius_m, speeds, chain.slide, dt)

        data.qpos[chain.qpos] = q0
        touching = self._contacts(chain, depth=0.0)
        traj_escaped = (
            sigma_start is None
            or self._min_singular_value is None
            or sigma_start >= self._min_singular_value
        )
        traj_moved = any(float(np.max(np.abs(np.asarray(pt) - q0))) > 1e-4 for pt in points)
        for point_idx, point in enumerate(points):
            data.qpos[chain.qpos] = point
            hit = self._contacts(chain, depth=self._penetration) - touching
            if hit:
                names = ", ".join(sorted(self._name(g) for g in hit))
                raise PlanError(FailureCode.COLLISION, f"the path collides with {names}")
            if self._limits is not None and self._limits.workspace is not None:
                pose = self._tcp_pose(chain, self._limits.workspace.frame)
                refusal = self._limits.check_pose(pose)
                if refusal is not None:
                    raise PlanError(
                        refusal[0], f"planned trajectory leaves safe workspace: {refusal[1]}"
                    )
            if self._min_singular_value is not None and sigma_start is not None:
                mujoco.mj_comPos(self._model, data)
                sigma = self._sigma_min(chain)
                traj_escaped = self._check_singularity(
                    sigma,
                    sigma_start,
                    traj_escaped,
                    point_idx == len(points) - 1,
                    "",
                    require_improvement=traj_moved,
                )
        return JointTrajectory(chain.joints, tuple(points), dt)

    def _check_singularity(
        self,
        sigma: float,
        sigma_start: float,
        escaped: bool,
        is_final: bool,
        prefix: str,
        *,
        require_improvement: bool = True,
    ) -> bool:
        threshold = self._min_singular_value
        assert threshold is not None
        if escaped:
            if sigma < threshold:
                raise PlanError(
                    FailureCode.SINGULARITY,
                    f"{prefix}path passes too close to a kinematic singularity "
                    f"(min singular value {sigma:.4f} < {threshold})",
                )
            return True
        if sigma < sigma_start - 1e-6:
            raise PlanError(
                FailureCode.SINGULARITY,
                f"{prefix}path moves deeper into a kinematic singularity "
                f"(min singular value {sigma:.4f} < {sigma_start:.4f})",
            )
        if sigma >= threshold:
            return True
        if is_final and require_improvement and sigma <= sigma_start + 1e-6:
            raise PlanError(
                FailureCode.SINGULARITY,
                f"{prefix}target remains near a kinematic singularity "
                f"(min singular value {sigma:.4f} < {threshold})",
            )
        return False

    def _jacobian(self, chain: _Chain) -> np.ndarray:
        jacp = np.zeros((3, self._model.nv))
        jacr = np.zeros((3, self._model.nv))
        if chain.tool_pos == (0.0, 0.0, 0.0):
            mujoco.mj_jacBody(self._model, self._data, jacp, jacr, chain.body)
        else:
            tcp_pos, _ = self._tcp_transform(chain)
            mujoco.mj_jac(
                self._model,
                self._data,
                jacp,
                jacr,
                np.asarray(tcp_pos, dtype=float),
                chain.body,
            )
        return np.vstack((jacp, jacr))[:, chain.dofs]

    def _sigma_min(self, chain: _Chain) -> float:
        jac = self._jacobian(chain)
        return float(np.linalg.svd(jac, compute_uv=False)[-1])

    def _effective_speeds(self, chain: _Chain, speed_scale: float) -> np.ndarray:
        speeds = chain.max_speeds.copy()
        if self._limits is not None:
            if self._limits.max_speed_m_s is not None:
                speeds = np.where(
                    chain.slide, np.minimum(speeds, self._limits.max_speed_m_s), speeds
                )
            if self._limits.max_speed_rad_s is not None:
                speeds = np.where(
                    ~chain.slide, np.minimum(speeds, self._limits.max_speed_rad_s), speeds
                )
        return speeds * speed_scale

    def _body_pose(self, chain: _Chain, frame: str) -> Pose:
        position = tuple(float(v) for v in self._data.xpos[chain.body])
        quat = self._data.xquat[chain.body]
        orientation = tuple(float(v) for v in (quat if quat[0] >= 0 else -quat))
        return Pose(frame, position, orientation)

    def _tcp_transform(
        self, chain: _Chain
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        pos = tuple(float(v) for v in self._data.xpos[chain.body])
        quat = self._data.xquat[chain.body]
        ori = tuple(float(v) for v in (quat if quat[0] >= 0 else -quat))
        if chain.tool_pos == (0.0, 0.0, 0.0) and chain.tool_quat == (1.0, 0.0, 0.0, 0.0):
            return pos, ori  # type: ignore[return-value]
        return compose_transform(pos, ori, chain.tool_pos, chain.tool_quat)  # type: ignore[arg-type]

    def _tcp_pose(self, chain: _Chain, frame: str) -> Pose:
        pos, ori = self._tcp_transform(chain)
        return Pose(frame, pos, ori)

    def _solve(self, chain: _Chain, target: Pose) -> tuple[np.ndarray | None, float, bool]:
        """Joint values that put the chain TCP (or body) at ``target`` (damped least squares)."""
        m, data = self._model, self._data
        goal_pos = np.asarray(target.position, dtype=float)
        goal_quat = np.asarray(target.orientation, dtype=float)
        local_rot_err = np.zeros(3)
        error = np.zeros(6)
        pos_err = math.inf
        clipped = False
        for _ in range(100):
            mujoco.mj_kinematics(m, data)
            mujoco.mj_comPos(m, data)
            cur_pos, cur_quat = self._tcp_transform(chain)
            cur_pos_arr = np.asarray(cur_pos, dtype=float)
            cur_quat_arr = np.asarray(cur_quat, dtype=float)
            error[:3] = goal_pos - cur_pos_arr
            mujoco.mju_subQuat(local_rot_err, goal_quat, cur_quat_arr)
            mujoco.mju_rotVecQuat(error[3:], local_rot_err, cur_quat_arr)
            pos_err = float(np.linalg.norm(error[:3]))
            if pos_err < 1e-5 and float(np.linalg.norm(error[3:])) < 1e-5:
                return data.qpos[chain.qpos].copy(), pos_err, False
            jac = self._jacobian(chain)
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
            proposed = data.qpos[chain.qpos] + step
            clipped = bool(
                np.any(proposed < chain.lower - 1e-9) or np.any(proposed > chain.upper + 1e-9)
            )
            data.qpos[chain.qpos] = np.clip(proposed, chain.lower, chain.upper)
        mujoco.mj_kinematics(m, data)
        mujoco.mj_comPos(m, data)
        cur_pos, _ = self._tcp_transform(chain)
        pos_err = float(np.linalg.norm(goal_pos - np.asarray(cur_pos, dtype=float)))
        return None, pos_err, clipped

    def _contacts(self, chain: _Chain, depth: float) -> set[int]:
        """Geoms outside the hand that it touches deeper than ``depth``."""
        mujoco.mj_fwdPosition(self._model, self._data)
        outside = set()
        for i in range(self._data.ncon):
            contact = self._data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            if (g1 in chain.geoms) != (g2 in chain.geoms) and contact.dist <= -depth:
                outside.add(g2 if g1 in chain.geoms else g1)
        return outside

    def _name(self, geom: int) -> str:
        name = self._model.geom(geom).name
        return name or self._model.body(self._model.geom_bodyid[geom]).name

    def _index(self, chain: Chain, max_m: float, max_rad: float) -> _Chain:
        m = self._model
        joints = [_id(m, mujoco.mjtObj.mjOBJ_JOINT, name) for name in chain.joints]
        body = _id(m, mujoco.mjtObj.mjOBJ_BODY, chain.body)
        # Every geom attached below the first chain joint moves with the hand.
        root = m.jnt_bodyid[joints[0]]
        geoms = set()
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            while b not in (root, 0):
                b = m.body_parentid[b]
            if b == root:
                geoms.add(g)
        slide = m.jnt_type[joints] == mujoco.mjtJoint.mjJNT_SLIDE
        limited = m.jnt_limited[joints].astype(bool)
        tool = chain.tool_frame
        return _Chain(
            joints=tuple(chain.joints),
            body=body,
            qpos=m.jnt_qposadr[joints],
            dofs=m.jnt_dofadr[joints],
            lower=np.where(limited, m.jnt_range[joints, 0], -np.inf),
            upper=np.where(limited, m.jnt_range[joints, 1], np.inf),
            slide=slide,
            max_speeds=np.where(slide, max_m, max_rad),
            geoms=frozenset(geoms),
            tool_pos=tool.position if tool is not None else (0.0, 0.0, 0.0),
            tool_quat=tool.orientation if tool is not None else (1.0, 0.0, 0.0, 0.0),
        )


def _blend_segments(
    q0: np.ndarray,
    segments: list[list[tuple[float, ...]]],
    blend_radius_m: float,
    speeds: np.ndarray,
    slide: np.ndarray,
    dt: float,
) -> list[tuple[float, ...]]:
    """Concatenate segment points, overlapping interior corners when ``blend_radius_m > 0``.

    Overlapping at most 1/3 of each adjacent segment's minimum-jerk deltas
    preserves exact final endpoint reach and keeps every joint within ``speeds``.
    """
    if len(segments) == 1 or blend_radius_m <= 0.0:
        return [point for seg in segments for point in seg]

    # Convert each segment into per-step deltas.
    deltas: list[list[np.ndarray]] = []
    prev = q0
    for seg in segments:
        seg_deltas = []
        for point in seg:
            arr = np.asarray(point, dtype=float)
            seg_deltas.append(arr - prev)
            prev = arr
        deltas.append(seg_deltas)

    linear_speeds = speeds[slide] if np.any(slide) else speeds
    max_linear_speed = float(np.max(linear_speeds)) if len(linear_speeds) else 0.05
    desired_overlap = max(1, math.ceil(blend_radius_m / max(max_linear_speed * dt, 1e-6)))

    combined = list(deltas[0])
    prev_len = len(deltas[0])
    for nxt in deltas[1:]:
        overlap = min(desired_overlap, prev_len // 3, len(nxt) // 3)
        if overlap > 0:
            for k in range(overlap):
                combined[-overlap + k] = combined[-overlap + k] + nxt[k]
            combined.extend(nxt[overlap:])
            prev_len = len(nxt) - overlap
        else:
            combined.extend(nxt)
            prev_len = len(nxt)

    points: list[tuple[float, ...]] = []
    pos = q0.copy()
    for delta in combined:
        pos = pos + delta
        points.append(tuple(float(v) for v in pos))
    return points


def _quat_angle(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    dot = abs(sum(x * y for x, y in zip(a, b, strict=True)))
    return 2.0 * math.acos(min(1.0, dot))


def _slerp(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float], t: float
) -> tuple[float, float, float, float]:
    q1 = np.asarray(a, dtype=float)
    q2 = np.asarray(b, dtype=float)
    dot = float(np.dot(q1, q2))
    if dot < 0.0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        out = q1 + t * (q2 - q1)
    else:
        theta = math.acos(min(1.0, dot))
        sin_theta = math.sin(theta)
        out = (math.sin((1.0 - t) * theta) * q1 + math.sin(t * theta) * q2) / sin_theta
    out = out / np.linalg.norm(out)
    if out[0] < 0.0:
        out = -out
    return tuple(float(v) for v in out)  # type: ignore[return-value]


def _sample_segment(start: Pose, end: Pose, step_m: float, step_rad: float) -> list[Pose]:
    dist = math.dist(start.position, end.position)
    angle = _quat_angle(start.orientation, end.orientation)
    steps = max(1, math.ceil(dist / step_m), math.ceil(angle / step_rad))
    samples: list[Pose] = []
    for i in range(1, steps + 1):
        t = i / steps
        pos = tuple(a + (b - a) * t for a, b in zip(start.position, end.position, strict=True))
        ori = end.orientation if i == steps else _slerp(start.orientation, end.orientation, t)
        samples.append(Pose(end.frame, pos, ori))  # type: ignore[arg-type]
    return samples


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"model has no {kind.name[6:].lower()} named {name!r}")
    return index
