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

from a2a_robots import FailureCode, PathCheck, Pose, SafetyLimits
from a2a_robots.planning import JointTrajectory, PlanError, Planner, interpolate


@dataclass(frozen=True, slots=True)
class Chain:
    """``joints`` move ``body``; ``move_to`` targets the pose of ``body``.

    Six joints reach any nearby pose; a seven-joint arm works too.
    """

    body: str
    joints: tuple[str, ...]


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


class MujocoPlanner(Planner):
    def __init__(
        self,
        model: mujoco.MjModel,
        chains: Mapping[str, Chain],
        *,
        max_speed_m_s: float = 0.05,
        max_speed_rad_s: float = 0.5,
        penetration_m: float = 1e-3,
        limits: SafetyLimits | None = None,
    ) -> None:
        """``max_speed_*`` cap slide and hinge joint speeds along the path.
        A contact deeper than ``penetration_m`` counts as a collision."""
        self._model = model
        self._data = mujoco.MjData(model)
        self._penetration = penetration_m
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

        goals: list[np.ndarray] = []
        for index, waypoint in enumerate(waypoints):
            goal = self._solve(chain, waypoint)
            if goal is None:
                prefix = f"waypoint {index}: " if len(waypoints) > 1 else ""
                raise PlanError(
                    FailureCode.UNREACHABLE, f"{prefix}no joint solution reaches the target"
                )
            goals.append(goal)
            data.qpos[chain.qpos] = goal

        speeds = self._effective_speeds(chain, speed_scale)
        segments: list[list[tuple[float, ...]]] = []
        prev = q0
        for goal in goals:
            segments.append(interpolate(prev, goal, speeds, dt))
            prev = goal
        points = _blend_segments(q0, segments, blend_radius_m, speeds, chain.slide, dt)

        data.qpos[chain.qpos] = q0
        touching = self._contacts(chain, depth=0.0)
        for point in points:
            data.qpos[chain.qpos] = point
            hit = self._contacts(chain, depth=self._penetration) - touching
            if hit:
                names = ", ".join(sorted(self._name(g) for g in hit))
                raise PlanError(FailureCode.COLLISION, f"the path collides with {names}")
            if self._limits is not None and self._limits.workspace is not None:
                pose = self._body_pose(chain, self._limits.workspace.frame)
                refusal = self._limits.check_pose(pose)
                if refusal is not None:
                    raise PlanError(
                        refusal[0], f"planned trajectory leaves safe workspace: {refusal[1]}"
                    )
        return JointTrajectory(chain.joints, tuple(points), dt)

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

    def _solve(self, chain: _Chain, target: Pose) -> np.ndarray | None:
        """Joint values that put the chain body at ``target`` (damped least squares)."""
        m, data = self._model, self._data
        goal_pos = np.asarray(target.position, dtype=float)
        goal_quat = np.asarray(target.orientation, dtype=float)
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        error = np.zeros(6)
        for _ in range(100):
            mujoco.mj_kinematics(m, data)
            mujoco.mj_comPos(m, data)
            error[:3] = goal_pos - data.xpos[chain.body]
            mujoco.mju_subQuat(error[3:], goal_quat, data.xquat[chain.body])
            if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-5:
                return data.qpos[chain.qpos].copy()
            mujoco.mj_jacBody(m, data, jacp, jacr, chain.body)
            jac = np.vstack((jacp, jacr))[:, chain.dofs]
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
            data.qpos[chain.qpos] = np.clip(data.qpos[chain.qpos] + step, chain.lower, chain.upper)
        return None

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


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"model has no {kind.name[6:].lower()} named {name!r}")
    return index
